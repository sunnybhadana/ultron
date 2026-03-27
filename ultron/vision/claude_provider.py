"""ClaudeVisionProvider — element grounding via Claude's vision API.

This provider sends a screenshot to the Claude API and asks it to locate
a UI element by natural-language description.  It requires no local model
weights, no external binaries (tesseract, etc.), and no torch version
constraints.

When to use
-----------
It is registered at priority=50, meaning VisionService tries OmniParser
(priority=20) first.  When OmniParser fails to label elements (e.g. because
Florence-2 needs torch≥2.4 and pytesseract is not installed), VisionService
automatically falls back to this provider.

Design notes
------------
- A single Claude API call per vision_find query (not per element).
- The screenshot is already at logical resolution when it arrives here
  (orchestrator rescales it before calling VisionService).
- Response is parsed with a lightweight JSON extractor — no fragile regex.
- Confidence is reported as 0.9 fixed (Claude vision is very reliable on UI).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Optional

from PIL import Image

from ultron.vision.base import BaseVisionProvider, UIElement, VisionResult

logger = logging.getLogger(__name__)


class ClaudeVisionProvider(BaseVisionProvider):
    """Locate UI elements using Claude's multimodal vision API.

    Requirements
    ------------
    - ANTHROPIC_API_KEY set in the environment (same key used by the LLM)
    - `anthropic` Python package installed

    Priority: 50  (fallback — tried after OmniParser)
    """

    PRIORITY = 50

    # Claude model used for vision queries — haiku is fast + cheap for this
    # use-case (element location, not complex reasoning).
    _VISION_MODEL = "claude-haiku-4-5-20251001"

    # Maximum image dimension sent to Claude (reduces tokens / cost).
    _MAX_DIM = 1280

    # System prompt — terse JSON-only response
    _SYSTEM = (
        "You are a UI element locator. "
        "The user will give you a screenshot and ask you to find a specific element. "
        "Respond ONLY with a valid JSON object — no explanation, no markdown fences. "
        "If found, return:\n"
        '{"found": true, "label": "<text visible on element>", '
        '"role": "<button|link|input|icon|text|menu_item|other>", '
        '"x": <left edge px>, "y": <top edge px>, '
        '"width": <px>, "height": <px>}\n'
        "If NOT found, return:\n"
        '{"found": false, "reason": "<why not found>"}'
    )

    # ── Identity ─────────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "claude-vision"

    @property
    def priority(self) -> int:
        return self.PRIORITY

    # ── Availability ─────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Available when the anthropic package is installed and API key is set."""
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False

    def availability_message(self) -> str:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return (
                "claude-vision: ANTHROPIC_API_KEY not set. "
                "Export it or add it to .env."
            )
        return (
            "claude-vision: 'anthropic' package not installed. "
            "Run: pip install anthropic"
        )

    # ── Capability flags ─────────────────────────────────────────────────────

    @property
    def supports_element_detection(self) -> bool:
        # We CAN enumerate elements but it would be expensive — disable this
        # capability so VisionService only calls us for targeted find_element.
        return False

    @property
    def supports_grounding(self) -> bool:
        return True

    # ── find_elements — not primary use-case ─────────────────────────────────

    def find_elements(self, image: Image.Image) -> list[UIElement]:
        """Not implemented — this provider is grounding-only."""
        return []

    # ── find_element — primary capability ────────────────────────────────────

    def find_element(
        self,
        image: Image.Image,
        query: str,
        top_k: int = 5,
    ) -> VisionResult:
        """Ask Claude to locate the element described by `query` in `image`.

        Returns a VisionResult with coordinates in the same pixel space as
        the input image (logical screen pixels).
        """
        try:
            b64, img_w, img_h = self._encode_image(image)
        except Exception as e:
            return VisionResult(
                success=False,
                error=f"claude-vision: image encoding failed — {e}",
                provider=self.name,
            )

        prompt = (
            f"Screenshot size: {img_w}×{img_h} pixels.\n"
            f"Find this element: {query}\n"
            "Give the bounding box in pixels relative to the screenshot."
        )

        try:
            raw = self._call_claude(b64, prompt)
        except Exception as e:
            return VisionResult(
                success=False,
                error=f"claude-vision: API call failed — {e}",
                provider=self.name,
            )

        parsed = self._parse_response(raw)
        if parsed is None:
            return VisionResult(
                success=False,
                error=(
                    f"claude-vision: could not parse response for '{query}'. "
                    f"Raw: {raw[:200]}"
                ),
                provider=self.name,
            )

        if not parsed.get("found"):
            reason = parsed.get("reason", "element not visible in screenshot")
            return VisionResult(
                success=False,
                error=f"claude-vision: {reason}",
                provider=self.name,
            )

        # Scale coordinates back to original image space if we downscaled
        scale = img_w / image.width   # ≤ 1.0
        x = int(parsed.get("x", 0) / scale)
        y = int(parsed.get("y", 0) / scale)
        w = int(parsed.get("width",  50) / scale)
        h = int(parsed.get("height", 20) / scale)

        element = UIElement(
            label=parsed.get("label", query),
            role=parsed.get("role", "element"),
            x=x,
            y=y,
            width=max(w, 1),
            height=max(h, 1),
            confidence=0.90,
            provider=self.name,
        )

        logger.info(
            f"claude-vision found '{query}': [{element.role}] '{element.label}' "
            f"at ({x},{y}) size={w}×{h}"
        )
        return VisionResult(
            success=True,
            element=element,
            elements=[element],
            provider=self.name,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _encode_image(self, image: Image.Image) -> tuple[str, int, int]:
        """Encode image as base64 PNG, downscaling if larger than _MAX_DIM."""
        img = image.convert("RGB")

        # Downscale proportionally so the longest dimension ≤ _MAX_DIM
        if max(img.width, img.height) > self._MAX_DIM:
            ratio = self._MAX_DIM / max(img.width, img.height)
            new_w = int(img.width * ratio)
            new_h = int(img.height * ratio)
            img = img.resize((new_w, new_h), Image.LANCZOS)
            logger.debug(
                f"claude-vision: downscaled to {img.width}×{img.height} "
                f"(ratio={ratio:.3f})"
            )

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        b64 = base64.standard_b64encode(buf.getvalue()).decode()
        return b64, img.width, img.height

    def _call_claude(self, b64_png: str, user_prompt: str) -> str:
        """Send one vision message to Claude and return the text response."""
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        message = client.messages.create(
            model=self._VISION_MODEL,
            max_tokens=256,
            system=self._SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64_png,
                            },
                        },
                        {
                            "type": "text",
                            "text": user_prompt,
                        },
                    ],
                }
            ],
        )
        return message.content[0].text.strip()

    @staticmethod
    def _parse_response(raw: str) -> Optional[dict]:
        """Extract JSON from Claude's response, even if wrapped in fences."""
        # Strip markdown fences if present
        text = raw.strip()
        fence = re.match(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fence:
            text = fence.group(1).strip()

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Find first {...} block
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass

        return None
