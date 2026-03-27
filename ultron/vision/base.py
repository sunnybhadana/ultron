"""Base abstractions for the Vision layer.

Design goals
------------
- Single Responsibility : each provider does one thing — take a PIL image,
  return UIElement objects.  Nothing else.
- Open / Closed         : drop a new provider file in ultron/vision/ — zero
  changes needed anywhere else.
- Liskov Substitution   : every provider is a drop-in for BaseVisionProvider.
- Interface Segregation : providers only implement what they can do; the
  VisionService (in __init__.py) decides which capability to call.
- Dependency Inversion  : the orchestrator depends on BaseVisionProvider /
  VisionService, never on OmniParserProvider or any concrete class.

Adding a new provider in the future
------------------------------------
1. Create  ultron/vision/my_provider.py
2. Subclass BaseVisionProvider
3. Implement is_available(), name, find_elements(), find_element()
4. Done — VisionService auto-discovers it at startup.

No other file needs to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
from PIL import Image


# ── Shared data model ─────────────────────────────────────────────────────────

@dataclass
class UIElement:
    """A single UI element detected on screen.

    Coordinates are always in *logical* screen pixels (same space as
    pyautogui / mouse_click).  Providers are responsible for converting
    from their own coordinate space (e.g. image pixels) to screen pixels.
    """

    label:       str               # human-readable text / description
    role:        str               # "button", "link", "input", "icon", "text", …
    x:           int               # left edge in screen pixels
    y:           int               # top edge in screen pixels
    width:       int
    height:      int
    confidence:  float = 1.0       # 0.0 – 1.0  (higher = more certain)
    provider:    str   = ""        # name of the provider that found this
    source_bbox: Optional[tuple[int, int, int, int]] = None  # raw provider coords

    # ── Convenience ──────────────────────────────────────────────────────────

    @property
    def centre(self) -> tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(x, y, width, height) in screen pixels."""
        return self.x, self.y, self.width, self.height

    def __str__(self) -> str:
        cx, cy = self.centre
        return (
            f'[{self.role}] "{self.label}" '
            f'bbox=({self.x},{self.y},{self.width},{self.height}) '
            f'centre=({cx},{cy}) conf={self.confidence:.2f} [{self.provider}]'
        )


@dataclass
class VisionResult:
    """Result returned by a provider's find_element() call."""

    success:   bool
    element:   Optional[UIElement] = None
    elements:  list[UIElement]     = field(default_factory=list)  # all candidates
    error:     str                 = ""
    provider:  str                 = ""


# ── Abstract base class ───────────────────────────────────────────────────────

class BaseVisionProvider(ABC):
    """Contract every vision provider must implement.

    A provider is a stateless (or lazily-stateful) object that:
    - takes a PIL screenshot
    - returns UIElement objects

    It must NOT know about the orchestrator, tools, or anything else in Ultron.
    It is purely: image in → elements out.
    """

    # ── Identity ─────────────────────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in logs and UIElement.provider field."""

    @property
    def priority(self) -> int:
        """Lower = tried first by VisionService.  Default 100."""
        return 100

    # ── Availability ─────────────────────────────────────────────────────────

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider's models / dependencies are ready.

        Called cheaply and frequently.  Should NOT load models — use lazy
        loading inside find_elements() / find_element() for that.
        """

    def availability_message(self) -> str:
        """Human-readable reason why is_available() returned False."""
        return f"{self.name} is not available."

    # ── Core capabilities ────────────────────────────────────────────────────

    @abstractmethod
    def find_elements(self, image: Image.Image) -> list[UIElement]:
        """Detect ALL interactive elements visible in the screenshot.

        Returns an unordered list.  May return an empty list if nothing
        is found.  Must NOT raise — return [] on any internal error.

        Args:
            image: PIL Image in RGB mode, already scaled to logical pixels.
        """

    @abstractmethod
    def find_element(
        self,
        image:  Image.Image,
        query:  str,
        top_k:  int = 5,
    ) -> VisionResult:
        """Find the element(s) best matching a natural-language query.

        Args:
            image:  PIL Image in RGB mode, logical pixel coordinates.
            query:  Natural language description, e.g. "PHP Introduction link".
            top_k:  Return at most this many candidates in VisionResult.elements.

        Returns:
            VisionResult where .element is the best match (or None if not found)
            and .elements contains the top_k candidates for debugging.
        """

    # ── Optional capability flags ─────────────────────────────────────────────
    # Providers override these to advertise what they support.
    # VisionService uses them to choose which provider to call.

    @property
    def supports_element_detection(self) -> bool:
        """Provider can enumerate all interactive elements (find_elements)."""
        return True

    @property
    def supports_grounding(self) -> bool:
        """Provider can find a specific element by text query (find_element)."""
        return True

    @property
    def supports_ocr(self) -> bool:
        """Provider can extract raw text from a region."""
        return False

    # ── Optional: text extraction (providers that support_ocr override this) ─

    def extract_text(self, image: Image.Image) -> str:
        """Extract all visible text from the image.

        Only meaningful if supports_ocr is True.
        Default raises NotImplementedError — override to use.
        """
        raise NotImplementedError(f"{self.name} does not support OCR extraction.")
