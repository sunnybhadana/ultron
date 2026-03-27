"""Data models for Ultron."""

from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime


@dataclass
class Document:
    """Represents an extracted document or chunk of text with metadata."""
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "unknown")

    @property
    def page(self) -> Optional[int]:
        return self.metadata.get("page")

    @property
    def chunk_index(self) -> Optional[int]:
        return self.metadata.get("chunk_index")

    def __repr__(self) -> str:
        src = self.source
        text_preview = self.text[:80] + "..." if len(self.text) > 80 else self.text
        return f"Document(source='{src}', text='{text_preview}')"


@dataclass
class ChunkMetadata:
    """Metadata attached to each chunk."""
    source: str
    chunk_index: int
    total_chunks: int
    page: Optional[int] = None
    heading: Optional[str] = None
    title: Optional[str] = None
    timestamp: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "source": self.source,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
        }
        if self.page is not None:
            d["page"] = self.page
        if self.heading:
            d["heading"] = self.heading
        if self.title:
            d["title"] = self.title
        if self.timestamp:
            d["timestamp"] = self.timestamp
        d.update(self.extra)
        return d


@dataclass
class SearchResult:
    """A single search result from the vector store."""
    text: str
    metadata: dict[str, Any]
    score: float
    document_id: Optional[str] = None

    @property
    def source(self) -> str:
        return self.metadata.get("source", "unknown")

    @property
    def page(self) -> Optional[int]:
        return self.metadata.get("page")

    def __repr__(self) -> str:
        text_preview = self.text[:60] + "..." if len(self.text) > 60 else self.text
        return f"SearchResult(score={self.score:.3f}, source='{self.source}', text='{text_preview}')"


@dataclass
class ToolResult:
    """Result from a tool execution."""
    success: bool
    output: Any = None
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def __repr__(self) -> str:
        status = "OK" if self.success else "FAIL"
        return f"ToolResult({status}, output={self.output!r})"


@dataclass
class ScreenRegion:
    """Represents a rectangular region on screen."""
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height


# ═══════════════════════════════════════════════════════════════════
#  MEMORY & LEARNING MODELS
# ═══════════════════════════════════════════════════════════════════


class FeedbackType:
    """Enum-like constants for feedback types."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    CORRECTION = "correction"


@dataclass
class Feedback:
    """A feedback entry capturing what went right or wrong."""
    feedback_type: str  # FeedbackType.POSITIVE | NEGATIVE | CORRECTION
    query: str
    original_response: str
    correction: Optional[str] = None
    domain: Optional[str] = None  # e.g., "java", "spring-boot", "python"
    tags: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_storable_text(self) -> str:
        """Convert feedback to text suitable for embedding and retrieval."""
        parts = [f"Query: {self.query}"]
        if self.feedback_type == FeedbackType.CORRECTION and self.correction:
            parts.append(f"Mistake: {self.original_response}")
            parts.append(f"Correction: {self.correction}")
        elif self.feedback_type == FeedbackType.POSITIVE:
            parts.append(f"Good response: {self.original_response}")
        elif self.feedback_type == FeedbackType.NEGATIVE:
            parts.append(f"Bad response (avoid this pattern): {self.original_response}")
        if self.domain:
            parts.append(f"Domain: {self.domain}")
        return "\n".join(parts)


@dataclass
class LearnedPattern:
    """A pattern or rule Ultron has learned from repeated interactions."""
    pattern: str  # Human-readable description of the pattern
    domain: str  # Domain this applies to
    confidence: float = 0.5  # 0.0 to 1.0 — increases with reinforcement
    times_reinforced: int = 1
    source_feedbacks: list[str] = field(default_factory=list)  # feedback IDs
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def reinforce(self, amount: float = 0.1):
        """Strengthen this pattern's confidence."""
        self.times_reinforced += 1
        self.confidence = min(1.0, self.confidence + amount)

    def decay(self, amount: float = 0.05):
        """Weaken this pattern if contradicted."""
        self.confidence = max(0.0, self.confidence - amount)

    def to_storable_text(self) -> str:
        return f"[{self.domain}] (confidence: {self.confidence:.2f}) {self.pattern}"


@dataclass
class AgentStep:
    """A single step in the agent execution loop."""
    step_type: str  # "plan", "retrieve", "generate", "verify", "learn"
    input_data: str
    output_data: str = ""
    success: bool = True
    error: Optional[str] = None
    duration_ms: Optional[int] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class AgentResult:
    """Complete result from the agent pipeline."""
    question: str
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    memory_used: list[str] = field(default_factory=list)
    patterns_applied: list[str] = field(default_factory=list)
    domain_detected: Optional[str] = None
    confidence: float = 0.0
    status: str = "success"
    error: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════
#  VISION AGENT & SKILL MODELS
# ═══════════════════════════════════════════════════════════════════


@dataclass
class ActionStep:
    """A single executable desktop action — keyboard, mouse, or screen.

    Stored inside SkillDefinition so skills can be replayed without LLM.
    Parameters support substitution via {placeholders}.
    """
    tool: str              # "keyboard" | "mouse" | "screen" | "wait"
    action: str            # e.g. "hotkey", "type_text", "click", "screenshot"
    params: dict[str, Any] = field(default_factory=dict)
    wait_after_ms: int = 200           # pause after executing (ms)
    checkpoint: bool = False           # take verification screenshot after
    description: str = ""              # human-readable label for debugging

    def substitute(self, variables: dict[str, str]) -> "ActionStep":
        """Return a copy with {placeholder} values filled in.

        Args:
            variables: Mapping of placeholder name → value.

        Returns:
            New ActionStep with substituted params.
        """
        new_params = {}
        for k, v in self.params.items():
            if isinstance(v, str):
                for var_name, var_val in variables.items():
                    v = v.replace(f"{{{var_name}}}", var_val)
            new_params[k] = v
        return ActionStep(
            tool=self.tool,
            action=self.action,
            params=new_params,
            wait_after_ms=self.wait_after_ms,
            checkpoint=self.checkpoint,
            description=self.description,
        )


@dataclass
class SkillDefinition:
    """A named, reusable sequence of ActionSteps for a task.

    Skills are the core of Ultron's speed advantage — once a task is
    learned via the discovery loop, it can be replayed instantly without
    any LLM calls.
    """
    skill_id: str
    name: str                          # e.g. "open_linkedin"
    description: str                   # natural language trigger description
    steps: list[ActionStep] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)   # declared {placeholder} names
    domain: str = "general"            # "browser" | "system" | "productivity" | etc.
    success_count: int = 0
    failure_count: int = 0
    avg_duration_ms: int = 0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_used_at: Optional[str] = None
    tags: list[str] = field(default_factory=list)

    @property
    def reliability(self) -> float:
        """Success rate 0.0–1.0. Returns 0.5 if never run."""
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 0.5

    def record_success(self, duration_ms: int):
        """Update stats after a successful run."""
        self.success_count += 1
        self.last_used_at = datetime.now().isoformat()
        # Running average
        total = self.success_count + self.failure_count
        self.avg_duration_ms = (
            (self.avg_duration_ms * (total - 1) + duration_ms) // total
        )

    def record_failure(self):
        """Update stats after a failed run."""
        self.failure_count += 1
        self.last_used_at = datetime.now().isoformat()


@dataclass
class SkillMatch:
    """Result of a skill library search."""
    skill: SkillDefinition
    score: float                       # semantic similarity 0.0–1.0
    variables: dict[str, str] = field(default_factory=dict)  # extracted params


@dataclass
class VisionTaskResult:
    """Result from the VisionAgent executing a task."""
    task: str
    success: bool
    skill_used: Optional[str] = None   # skill_id if skill was replayed
    steps_taken: int = 0
    duration_ms: int = 0
    screenshot_path: Optional[str] = None  # final state screenshot
    error: Optional[str] = None
    newly_learned: bool = False        # True if this task was discovered and saved
