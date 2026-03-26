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
