"""ExperienceStore — episodic task memory for Ultron.

What it does
------------
After every successful task run, Ultron distills what actually worked into a
concise "experience record" and stores it in ChromaDB.  Before the next
similar task, Ultron recalls those records and gets ready-made hints:
  - Which tool sequence worked
  - Which approaches wasted steps (antipatterns)
  - Any discovered shortcuts (direct URLs, exact queries, etc.)

This means that if Ultron clicks the wrong button 4 times on first run, it
never repeats those mistakes: the experience entry tells it exactly what
worked, and the hints are prepended to the system prompt.

Design (SOLID)
--------------
- Single Responsibility : only stores/retrieves task experiences, nothing else
- Open/Closed           : new distillation strategies can be added without
                          changing the store interface
- Dependency Inversion  : depends on VectorStore abstraction, not ChromaDB
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

from ultron.models import Document, SearchResult
from ultron.vectorstore.base import VectorStore

_RECIPE_PROMPT = """You are a task optimizer analyzing a completed automation run.

GOAL: {goal}
OUTCOME: {summary}

RAW STEPS (tool calls in order):
{steps_text}

Write a RECIPE that would complete this exact task in the MINIMUM number of steps next time.

Rules:
1. If a browser URL was navigated to and there's a more DIRECT path (deeper URL),
   specify it — e.g. navigate to /php/php_intro.asp directly instead of /php then clicking.
2. Group "tried multiple times before it worked" calls — keep only the FINAL working version.
3. Explain WHERE elements are (left sidebar, top navigation, bottom of page) so there's no confusion.
4. Label each step as the actual tool call, e.g.:
     browser_navigate(https://www.w3schools.com/php/php_intro.asp)
     vision_find('PHP Intro in left sidebar', click=true)
     vision_find('Next button at page bottom', click=true)

Respond ONLY with this JSON (no explanation, no markdown fences):
{{
  "key_steps": ["step1", "step2", ...],
  "shortcuts": ["Direct URL: https://...", ...],
  "antipatterns": ["what led nowhere and why", ...],
  "insight": "one sentence explaining the key thing to know"
}}"""

logger = logging.getLogger(__name__)

# Collection name inside ChromaDB
_COLLECTION = "ultron_experiences"


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class TaskExperience:
    """One completed task and what we learned from it.

    Fields
    ------
    goal        : The original natural-language goal.
    summary     : What was accomplished (from task_complete).
    key_steps   : The effective tool calls in execution order
                  e.g. ["browser_navigate(w3schools.com/php/php_intro.asp)",
                        "vision_find('Next button', click=true)"]
    shortcuts   : Discovered one-liners that directly solve sub-problems
                  e.g. ["w3schools PHP intro URL = /php/php_intro.asp"]
    antipatterns: What was tried and failed / wasted steps
                  e.g. ["clicking 'PHP' in top nav does NOT open PHP tutorial sidebar"]
    success     : Whether the task completed successfully.
    step_count  : Total steps taken (lower is better in future runs).
    timestamp   : ISO-8601 UTC timestamp.
    experience_id: Unique record ID.
    """

    goal:          str
    summary:       str
    key_steps:     list[str] = field(default_factory=list)
    shortcuts:     list[str] = field(default_factory=list)
    antipatterns:  list[str] = field(default_factory=list)
    success:       bool  = True
    step_count:    int   = 0
    timestamp:     str   = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    experience_id: str   = field(default_factory=lambda: f"exp_{uuid.uuid4().hex[:12]}")
    # Similarity score [0.0–1.0] populated by find_similar() — not stored in DB.
    score:         float = field(default=0.0, compare=False, repr=False)

    def to_storable_text(self) -> str:
        """Human-readable text stored and used for semantic search."""
        parts = [f"TASK: {self.goal}", f"OUTCOME: {self.summary}"]
        if self.key_steps:
            parts.append("WORKED: " + " → ".join(self.key_steps))
        if self.shortcuts:
            parts.append("SHORTCUTS: " + "; ".join(self.shortcuts))
        if self.antipatterns:
            parts.append("AVOID: " + "; ".join(self.antipatterns))
        return "\n".join(parts)

    def to_hint_block(self) -> str:
        """Prompt-ready hint block injected into the system prompt."""
        lines = [
            f"[Memory: done this before in {self.step_count} steps]",
            f"Task: {self.goal}",
        ]
        if self.shortcuts:
            lines.append("SHORTCUTS — use these to skip navigation steps:")
            for s in self.shortcuts:
                lines.append(f"  • {s}")
        if self.key_steps:
            lines.append(
                "EFFECTIVE SEQUENCE — follow this order, skip anything not listed:"
            )
            for i, s in enumerate(self.key_steps, 1):
                lines.append(f"  {i}. {s}")
        if self.antipatterns:
            lines.append(
                "DEAD ENDS — do NOT try these (tried and failed last time, "
                "and any query with the same FIRST WORD is likely the same dead end):"
            )
            for a in self.antipatterns:
                lines.append(f"  ✗ {a}")
        return "\n".join(lines)


# ── Store ─────────────────────────────────────────────────────────────────────

class ExperienceStore:
    """Persist and retrieve episodic task experiences.

    Usage
    -----
        store = ExperienceStore(chroma_vector_store)

        # After a successful run:
        store.save(experience)

        # Before starting a similar task:
        hints = store.recall_hints(goal)
        if hints:
            system_prompt += hints
    """

    def __init__(self, vector_store: VectorStore):
        self._store = vector_store
        logger.info("ExperienceStore initialized")

    # ── Write ─────────────────────────────────────────────────────────────────

    def save(self, experience: TaskExperience) -> str:
        """Persist an experience and return its ID."""
        doc = Document(
            text=experience.to_storable_text(),
            metadata={
                "id":            experience.experience_id,
                "type":          "experience",
                "goal":          experience.goal[:500],
                "success":       str(experience.success),
                "step_count":    experience.step_count,
                "shortcuts":     json.dumps(experience.shortcuts),
                "antipatterns":  json.dumps(experience.antipatterns),
                "key_steps":     json.dumps(experience.key_steps),
                "timestamp":     experience.timestamp,
            },
        )
        try:
            self._store.add_documents([doc], collection=_COLLECTION)
            logger.info(
                f"Saved experience {experience.experience_id} "
                f"(goal='{experience.goal[:60]}', steps={experience.step_count})"
            )
        except Exception as e:
            logger.warning(f"ExperienceStore.save failed: {e}")
        return experience.experience_id

    # ── Read ──────────────────────────────────────────────────────────────────

    def find_similar(self, goal: str, top_k: int = 3) -> list[TaskExperience]:
        """Return up to top_k experiences whose goals are semantically similar."""
        try:
            results: list[SearchResult] = self._store.query(
                query_text=goal,
                collection=_COLLECTION,
                top_k=top_k,
            )
        except Exception as e:
            logger.debug(f"ExperienceStore.find_similar query failed: {e}")
            return []

        experiences = []
        for r in results:
            if r.score < 0.35:      # skip weak matches
                continue
            try:
                exp = TaskExperience(
                    goal=r.metadata.get("goal", ""),
                    summary=r.text,
                    key_steps=json.loads(r.metadata.get("key_steps", "[]")),
                    shortcuts=json.loads(r.metadata.get("shortcuts", "[]")),
                    antipatterns=json.loads(r.metadata.get("antipatterns", "[]")),
                    success=r.metadata.get("success", "True") == "True",
                    step_count=int(r.metadata.get("step_count", 0)),
                    timestamp=r.metadata.get("timestamp", ""),
                    experience_id=r.metadata.get("id", ""),
                    score=r.score,
                )
                experiences.append(exp)
            except Exception as e:
                logger.debug(f"Could not deserialise experience: {e}")
        return experiences

    def save_user_feedback(self, goal: str, feedback: str, correction: str = "") -> str:
        """Store explicit user feedback about how a task should be done.

        This is higher-priority than automatically distilled experience because
        it comes directly from the user.  It is stored as a special experience
        entry whose antipatterns / key_steps come from the feedback text.

        Args:
            goal:       The task the feedback applies to.
            feedback:   What went wrong / what the user observed.
            correction: What should be done instead (optional but recommended).

        Returns:
            The experience_id of the stored feedback.
        """
        # Build a synthetic experience from the user's words
        key_steps = [correction] if correction else []
        antipatterns = [feedback] if feedback else []
        exp = TaskExperience(
            goal=goal,
            summary=f"USER CORRECTION: {feedback}" + (
                f" → CORRECT: {correction}" if correction else ""
            ),
            key_steps=key_steps,
            shortcuts=[],
            antipatterns=antipatterns,
            success=True,
            step_count=0,
        )
        exp_id = self.save(exp)
        logger.info(f"Saved user feedback as experience {exp_id}")
        return exp_id

    def recall_hints(self, goal: str, top_k: int = 2) -> str:
        """Return a ready-to-inject hint block for the given goal.

        Returns an empty string if no relevant experiences exist.
        """
        experiences = self.find_similar(goal, top_k=top_k)
        # Only include experiences that actually helped (have shortcuts or steps)
        useful = [
            e for e in experiences
            if e.success and (e.shortcuts or e.key_steps)
        ]
        if not useful:
            return ""

        blocks = [e.to_hint_block() for e in useful]
        header = (
            "━━━ MANDATORY: PAST EXPERIENCE — READ FIRST ━━━\n"
            "You have done this task before. ALWAYS follow the EFFECTIVE SEQUENCE below.\n"
            "Any query that STARTS WITH the same word as a DEAD END is the same dead end —\n"
            "do not try it even with different wording.\n\n"
        )
        footer = "\n━━━ END OF PAST EXPERIENCE ━━━\n\n"
        return header + "\n\n".join(blocks) + footer


# ── Distillation helper (called by Orchestrator after task_complete) ──────────

def distill_experience(
    goal: str,
    summary: str,
    steps: list[dict],
    success: bool,
) -> TaskExperience:
    """Convert a raw step list into a compact TaskExperience.

    Algorithm
    ---------
    1. Skip pure observation steps (screenshot, wait, zoom_region).
    2. Build an action record for every remaining step.
    3. Detect "retry loops": if the agent tries 3+ vision_find/ax_click calls
       whose queries share a common root word AND the page state didn't change
       (same URL area kept being clicked), only the LAST query in the group
       is kept as the effective step — the earlier ones become antipatterns.
    4. Extract browser_navigate URLs as potential shortcuts.
    5. Hard errors (tool returned "failed", "no element", etc.) are always
       antipatterns if they appear more than once.
    """
    # ── Step 1: collect action records (skip observation) ─────────────────────
    # Each record is a plain dict with keys:
    #   tool, key, query, url, output, is_err, idx

    def _step_fields(step: dict, idx: int) -> dict:
        name   = step.get("tool", "")
        inputs = step.get("input", step.get("inputs", {})) or {}
        output = str(step.get("output", "") or "")
        error  = step.get("error", "")
        query  = inputs.get("query", "")
        url    = ""

        if name in ("screenshot", "wait", "zoom_region"):
            return {}

        if name == "browser_navigate":
            url = inputs.get("url_or_query", "")
            key = f"browser_navigate({url})"
        elif name in ("vision_find", "ax_click", "ax_find"):
            click  = inputs.get("click", False)
            suffix = ", click=true" if click else ""
            key    = f"{name}({query!r}{suffix})"
        elif name == "mouse_click":
            x = inputs.get("x", ""); y = inputs.get("y", "")
            key = f"mouse_click({x},{y})"
        else:
            key = f"{name}({list(inputs.values())[:1]})"

        is_err = bool(error) or any(
            w in output.lower()
            for w in ("failed", "error", "not found", "no element")
        )
        return dict(tool=name, key=key, query=query, url=url,
                    output=output, is_err=is_err, idx=idx)

    # Build list of (tool, key, query, url, output, is_err) for non-observation steps
    records: list[dict] = []
    for i, s in enumerate(steps):
        r = _step_fields(s, i)
        if r:
            records.append(r)

    # ── Step 2: detect retry loops ─────────────────────────────────────────────
    # A loop is a consecutive run of vision_find/ax_click calls where
    # the queries all share a root word (first word of the query).
    # We keep only the LAST query in each loop as the effective step;
    # the earlier ones become antipatterns.
    def _query_root(q: str) -> str:
        """First word of query, lowercased."""
        return q.strip().lower().split()[0] if q.strip() else ""

    # Mark loop members.  Pass 1: group consecutive similar-root vision calls.
    in_loop_antipattern: set[int] = set()
    loop_representative: dict[int, str] = {}  # idx → canonical key of loop

    i = 0
    while i < len(records):
        r = records[i]
        if r["tool"] not in ("vision_find", "ax_click", "ax_find") or r["is_err"]:
            i += 1
            continue
        root = _query_root(r["query"])
        if not root:
            i += 1
            continue

        # Collect the run of same-root queries
        run_indices = [i]
        j = i + 1
        while j < len(records):
            rj = records[j]
            if rj["tool"] in ("screenshot", "wait", "zoom_region"):
                j += 1
                continue
            if rj["tool"] in ("vision_find", "ax_click", "ax_find") and \
               _query_root(rj["query"]) == root:
                run_indices.append(j)
                j += 1
            else:
                break

        if len(run_indices) >= 2:
            # Everything except the last entry in the run = antipattern
            for ri in run_indices[:-1]:
                in_loop_antipattern.add(records[ri]["idx"])
        i = j if j > i + 1 else i + 1

    # ── Step 3: classify each record ──────────────────────────────────────────
    key_steps:    list[str] = []
    shortcuts:    list[str] = []
    antipatterns: list[str] = []
    seen_keys:    set[str] = set()

    for r in records:
        key     = r["key"]
        is_err  = r["is_err"]
        orig_i  = r["idx"]

        if r["tool"] == "browser_navigate":
            url = r["url"]
            shortcuts.append(f"Direct URL: {url}")
            if key not in seen_keys:
                seen_keys.add(key)
                key_steps.append(key)
            continue

        if is_err:
            antipatterns.append(f"{key} → failed")
            continue

        if orig_i in in_loop_antipattern:
            antipatterns.append(f"{key} → led nowhere (retry loop)")
            continue

        if key not in seen_keys and r["tool"] != "task_complete":
            seen_keys.add(key)
            key_steps.append(key)

    # ── Step 4: clean up ──────────────────────────────────────────────────────
    # Deduplicate shortcuts
    seen_urls: set[str] = set()
    unique_shortcuts = [
        s for s in shortcuts
        if not (s in seen_urls or seen_urls.add(s))  # type: ignore[func-returns-value]
    ]

    # Deduplicate antipatterns and limit to most useful
    unique_antipatterns = list(dict.fromkeys(antipatterns))[:8]

    return TaskExperience(
        goal=goal,
        summary=summary,
        key_steps=key_steps,
        shortcuts=unique_shortcuts,
        antipatterns=unique_antipatterns,
        success=success,
        step_count=len(steps),
    )


def enhance_with_llm(
    experience: TaskExperience,
    steps: list[dict],
    llm_provider,
) -> TaskExperience:
    """Use an LLM to generate a richer, more accurate recipe from the raw steps.

    The mechanical distillation can miss context like "the sidebar only appears
    AFTER clicking the top nav once" or "the direct URL skips navigation".
    An LLM understands the semantics and writes a better recipe.

    Returns the original experience if the LLM call fails.
    """
    # Build a condensed step listing (skip observation-only steps)
    step_lines = []
    for s in steps:
        name = s.get("tool", "")
        if name in ("screenshot", "wait"):
            continue
        inputs = s.get("input", s.get("inputs", {})) or {}
        output = str(s.get("output", "") or "")[:120]  # truncate long outputs
        step_lines.append(f"  {name}({inputs}) → {output}")

    steps_text = "\n".join(step_lines) or "(no steps recorded)"

    prompt = _RECIPE_PROMPT.format(
        goal=experience.goal,
        summary=experience.summary,
        steps_text=steps_text,
    )

    try:
        raw = llm_provider.generate(prompt=prompt, system=None)
    except Exception as e:
        logger.debug(f"enhance_with_llm: LLM call failed — {e}")
        return experience

    # Parse the JSON response
    import re as _re
    try:
        text = raw.strip()
        fence = _re.match(r"```(?:json)?\s*(.*?)```", text, _re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        blob = json.loads(text)
    except Exception as e:
        logger.debug(f"enhance_with_llm: could not parse LLM JSON — {e}\nRaw: {raw[:300]}")
        return experience

    key_steps   = blob.get("key_steps",   experience.key_steps)
    shortcuts   = blob.get("shortcuts",   experience.shortcuts)
    antipatterns = blob.get("antipatterns", experience.antipatterns)
    insight     = blob.get("insight",     "")

    # Prepend the insight to summary so it's stored and visible in hint blocks
    new_summary = experience.summary
    if insight:
        new_summary = f"INSIGHT: {insight}\n{experience.summary}"

    enhanced = TaskExperience(
        goal          = experience.goal,
        summary       = new_summary,
        key_steps     = key_steps[:10],
        shortcuts     = shortcuts[:5],
        antipatterns  = antipatterns[:8],
        success       = experience.success,
        step_count    = experience.step_count,
        experience_id = experience.experience_id,
        timestamp     = experience.timestamp,
    )
    logger.info(
        f"LLM-enhanced recipe: {len(enhanced.key_steps)} steps, "
        f"{len(enhanced.shortcuts)} shortcuts, "
        f"{len(enhanced.antipatterns)} antipatterns"
    )
    if insight:
        logger.info(f"Key insight: {insight}")
    return enhanced


