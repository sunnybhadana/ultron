"""OmniParser v2 vision provider.

What is OmniParser?
-------------------
Microsoft's OmniParser v2 is a two-stage pipeline:
  1. YOLO-based detector  → finds every interactive element (buttons, links,
                            inputs, icons) and returns bounding boxes.
  2. Florence-2 captioner → reads each cropped region and labels it in plain
                            English ("PHP Introduction", "Next button", etc.)

Combined, it turns a raw screenshot into a labelled map of every clickable
thing on screen — purely from pixels, no OS API required.

Model weights
-------------
Stored under:  <DATA_DIR>/models/omniparser/
  icon_detect/model.pt      (~23 MB)   — YOLO detector
  icon_caption/             (~900 MB)  — Florence-2 captioner

Auto-downloaded from HuggingFace on first use:
  microsoft/OmniParser-v2.0

First run will download ~1.2 GB.  Subsequent runs load from disk (<2 s).

Cross-platform
--------------
Pure PyTorch / HuggingFace — works identically on macOS, Linux, Windows.
Uses MPS (Apple Silicon) / CUDA / CPU automatically.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from ultron.vision.base import BaseVisionProvider, UIElement, VisionResult

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

HUGGINGFACE_REPO  = "microsoft/OmniParser-v2.0"
DETECT_SUBDIR     = "icon_detect"
CAPTION_SUBDIR    = "icon_caption"
DEFAULT_MODEL_DIR = Path("ultron_data/models/omniparser")

# Detection confidence threshold — boxes below this are discarded
DETECT_CONFIDENCE = 0.05

# IOU threshold for NMS (non-maximum suppression)
NMS_IOU_THRESHOLD = 0.7

# Max elements to caption per screenshot (keeps latency reasonable)
MAX_ELEMENTS = 50


# ── Provider ─────────────────────────────────────────────────────────────────

class OmniParserProvider(BaseVisionProvider):
    """OmniParser v2 — cross-platform, vision-only UI element detection.

    Responsibilities (Single Responsibility Principle):
      - Download model weights on first use.
      - Run YOLO detection on a screenshot.
      - Run Florence-2 captioning on each detected region.
      - Return UIElement objects in screen coordinates.

    Everything else (choosing when to call this, coordinating with other
    providers, deciding what to click) lives in VisionService or the
    orchestrator.
    """

    # ── Identity / priority ─────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "omniparser-v2"

    @property
    def priority(self) -> int:
        return 20   # tried after AX API (priority 10), before raw pyautogui

    # ── Constructor ──────────────────────────────────────────────────────────

    def __init__(self, model_dir: Optional[Path | str] = None):
        """
        Args:
            model_dir: Directory where model weights are stored / downloaded.
                       Defaults to ultron_data/models/omniparser/.
        """
        self._model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self._detect_model = None   # lazy-loaded YOLO model
        self._caption_model = None  # lazy-loaded Florence-2 model
        self._caption_processor = None
        self._device: Optional[str] = None
        self._available: Optional[bool] = None  # None = not yet checked

    # ── Availability ─────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True when PyTorch + ultralytics + transformers are importable."""
        if self._available is not None:
            return self._available
        try:
            import torch          # noqa: F401
            import ultralytics    # noqa: F401
            import transformers   # noqa: F401
            self._available = True
        except ImportError:
            self._available = False
        return self._available

    def availability_message(self) -> str:
        return (
            "OmniParser requires: pip install torch ultralytics transformers\n"
            "Models (~1.2 GB) auto-download from HuggingFace on first use."
        )

    # ── Model management ─────────────────────────────────────────────────────

    def _get_device(self) -> str:
        if self._device:
            return self._device
        import torch
        if torch.cuda.is_available():
            self._device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"
        logger.info(f"OmniParser using device: {self._device}")
        return self._device

    def _ensure_weights(self) -> bool:
        """Download model weights from HuggingFace if not present.

        Returns True when weights are ready.
        """
        detect_path  = self._model_dir / DETECT_SUBDIR / "model.pt"
        caption_path = self._model_dir / CAPTION_SUBDIR / "config.json"

        if detect_path.exists() and caption_path.exists():
            return True

        logger.info(
            f"OmniParser weights not found at {self._model_dir}. "
            f"Downloading from HuggingFace ({HUGGINGFACE_REPO}) — ~1.2 GB …"
        )
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=HUGGINGFACE_REPO,
                local_dir=str(self._model_dir),
                ignore_patterns=["*.md", "*.txt", "*.gitattributes"],
            )
            logger.info("OmniParser weights downloaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to download OmniParser weights: {e}")
            return False

    def _load_detect_model(self):
        """Lazy-load the YOLO detection model."""
        if self._detect_model is not None:
            return self._detect_model
        if not self._ensure_weights():
            raise RuntimeError("OmniParser weights unavailable.")
        from ultralytics import YOLO
        model_path = self._model_dir / DETECT_SUBDIR / "model.pt"
        logger.info(f"Loading OmniParser detection model from {model_path}")
        self._detect_model = YOLO(str(model_path))
        return self._detect_model

    def _load_caption_model(self):
        """Lazy-load the Florence-2 caption model.

        Returns (model, processor) or raises RuntimeError if unavailable.
        Florence-2 requires torch>=2.4 — on Intel Mac (max torch 2.2.2) this
        will fail.  Callers should catch and fall back to _ocr_caption().
        """
        if self._caption_model is not None:
            return self._caption_model, self._caption_processor
        if not self._ensure_weights():
            raise RuntimeError("OmniParser weights unavailable.")
        import torch
        import torch as _torch
        # Soft-check: transformers requires torch>=2.4 for Florence-2
        torch_ver = tuple(int(x) for x in _torch.__version__.split(".")[:2])
        if torch_ver < (2, 4):
            raise RuntimeError(
                f"Florence-2 caption model requires torch>=2.4, found {_torch.__version__}. "
                "Falling back to OCR captioning."
            )
        from transformers import AutoProcessor, AutoModelForCausalLM
        caption_path = str(self._model_dir / CAPTION_SUBDIR)
        device = self._get_device()
        logger.info(f"Loading OmniParser caption model from {caption_path}")
        self._caption_processor = AutoProcessor.from_pretrained(
            caption_path, trust_remote_code=True
        )
        self._caption_model = AutoModelForCausalLM.from_pretrained(
            caption_path, trust_remote_code=True
        ).to(device)
        self._caption_model.eval()
        return self._caption_model, self._caption_processor

    @staticmethod
    def _preprocess_for_ocr(crop: Image.Image) -> Image.Image:
        """Pre-process a cropped region for better OCR accuracy.

        Steps applied (all pure-Pillow, no OpenCV dependency):
          1. Upscale small crops to at least 96×96 px (3× min upscale)
             — pytesseract needs at least ~20px font height to work reliably.
          2. Convert to greyscale.
          3. Auto-level: stretch histogram to full 0-255 range.
          4. Apply a light sharpening pass via a 3×3 unsharp mask.
        """
        from PIL import ImageFilter, ImageEnhance, ImageOps

        w, h = crop.size

        # 1. Upscale: ensure smallest dimension ≥ 96 px, scale up at least 3×
        min_dim = min(w, h)
        if min_dim < 1:
            return crop

        target_scale = max(3, 96 // max(min_dim, 1))   # integer 3× minimum
        if target_scale > 1:
            crop = crop.resize((w * target_scale, h * target_scale), Image.NEAREST)

        # 2. Greyscale
        crop = crop.convert("L")

        # 3. Auto-level (stretch contrast so text is crisp black on white)
        crop = ImageOps.autocontrast(crop, cutoff=2)

        # 4. Sharpen slightly
        crop = crop.filter(ImageFilter.SHARPEN)

        return crop

    def _ocr_caption(self, image: Image.Image, x1: int, y1: int, x2: int, y2: int) -> str:
        """OCR-based label extraction — fallback when Florence-2 is unavailable.

        Strategy (tries each in order, returns first that works):
          1. pytesseract  — fast, widely available (with pre-processing)
          2. easyocr      — more accurate, heavier
          3. empty string — silent fallback, YOLO boxes still usable by matcher
        """
        raw_crop = image.crop((x1, y1, x2, y2))
        if raw_crop.width < 2 or raw_crop.height < 2:
            return ""

        processed = self._preprocess_for_ocr(raw_crop)

        # Try pytesseract first (lightweight) — try both single-line and block modes
        try:
            import pytesseract
            for psm in ("7", "6", "11"):
                text = pytesseract.image_to_string(
                    processed, config=f"--psm {psm} --oem 3"
                ).strip()
                # Strip OCR noise characters
                text = "".join(c for c in text if c.isprintable()).strip()
                if text:
                    return text
        except Exception:
            pass

        # Try easyocr (heavier but more accurate on icons)
        try:
            import easyocr
            import numpy as np
            if not hasattr(self, "_easyocr_reader"):
                self._easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            results = self._easyocr_reader.readtext(
                np.array(processed), detail=0, paragraph=True
            )
            text = " ".join(results).strip()
            if text:
                return text
        except Exception:
            pass

        return ""

    # ── Inference helpers ─────────────────────────────────────────────────────

    def _detect_boxes(
        self, image: Image.Image
    ) -> list[tuple[int, int, int, int, float]]:
        """Run YOLO and return list of (x1, y1, x2, y2, confidence)."""
        model = self._load_detect_model()
        results = model(
            image,
            conf=DETECT_CONFIDENCE,
            iou=NMS_IOU_THRESHOLD,
            verbose=False,
        )
        boxes = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                boxes.append((x1, y1, x2, y2, conf))
        return boxes

    def _caption_region(
        self, image: Image.Image, x1: int, y1: int, x2: int, y2: int
    ) -> str:
        """Caption a detected region — Florence-2 preferred, OCR fallback.

        On Intel Mac (torch<=2.2.2) Florence-2 is unavailable; we transparently
        fall back to pytesseract / easyocr without any user intervention.
        """
        # Try Florence-2 first
        try:
            model, processor = self._load_caption_model()
            import torch

            crop = image.crop((x1, y1, x2, y2))
            if crop.width < 2 or crop.height < 2:
                return ""

            device = self._get_device()
            task   = "<CAPTION>"
            inputs = processor(text=task, images=crop, return_tensors="pt").to(device)

            with torch.no_grad():
                generated = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=64,
                    num_beams=1,
                )
            caption = processor.batch_decode(generated, skip_special_tokens=True)[0]
            caption = caption.replace(task, "").strip()
            return caption

        except RuntimeError as e:
            # Expected on Intel Mac (torch<2.4) — log once then use OCR forever
            if not getattr(self, "_caption_fallback_logged", False):
                logger.info(
                    f"Florence-2 unavailable ({e}). "
                    "Using OCR captioning instead (pytesseract / easyocr)."
                )
                self._caption_fallback_logged = True
            return self._ocr_caption(image, x1, y1, x2, y2)

        except Exception as e:
            logger.debug(f"Caption failed: {e}")
            return self._ocr_caption(image, x1, y1, x2, y2)

    def _infer_role(self, caption: str, w: int, h: int) -> str:
        """Infer a semantic role from caption text and element size."""
        c = caption.lower()
        if any(k in c for k in ("button", "btn", "click", "submit", "next", "prev")):
            return "button"
        if any(k in c for k in ("link", "href", "url", "visit")):
            return "link"
        if any(k in c for k in ("input", "field", "search", "type", "enter text")):
            return "input"
        if any(k in c for k in ("checkbox", "check box", "toggle")):
            return "checkbox"
        if any(k in c for k in ("menu", "dropdown", "select")):
            return "menu"
        if w < 40 and h < 40:
            return "icon"
        return "element"

    # ── Public API (implements BaseVisionProvider) ────────────────────────────

    def find_elements(self, image: Image.Image) -> list[UIElement]:
        """Detect all interactive elements and return UIElement list."""
        if not self.is_available():
            logger.warning(self.availability_message())
            return []

        img_rgb = image.convert("RGB")
        sw, sh  = img_rgb.size   # screen / image dimensions

        try:
            t0    = time.perf_counter()
            boxes = self._detect_boxes(img_rgb)
            boxes = boxes[:MAX_ELEMENTS]   # cap for latency

            elements: list[UIElement] = []
            for i, (x1, y1, x2, y2, conf) in enumerate(boxes):
                caption = self._caption_region(img_rgb, x1, y1, x2, y2)
                w = x2 - x1
                h = y2 - y1
                elements.append(UIElement(
                    label       = caption or f"element_{i}",
                    role        = self._infer_role(caption, w, h),
                    x           = x1,
                    y           = y1,
                    width       = w,
                    height      = h,
                    confidence  = conf,
                    provider    = self.name,
                    source_bbox = (x1, y1, x2, y2),
                ))

            elapsed = time.perf_counter() - t0
            logger.info(
                f"OmniParser: found {len(elements)} elements "
                f"in {elapsed:.2f}s on {sw}×{sh} image"
            )
            return elements

        except Exception as e:
            logger.error(f"OmniParser find_elements failed: {e}", exc_info=True)
            return []

    def find_element(
        self,
        image:  Image.Image,
        query:  str,
        top_k:  int = 5,
    ) -> VisionResult:
        """Find the element best matching a natural-language query.

        Matching strategy:
          1. Run find_elements() to get the full labelled element map.
          2. Score each element label against the query using word-overlap
             (same scoring approach as the AX tool so behaviour is consistent).
          3. Return the highest-scoring element above a minimum threshold.
        """
        elements = self.find_elements(image)
        if not elements:
            return VisionResult(
                success=False,
                error=f"OmniParser found no elements on screen (query: '{query}')",
                provider=self.name,
            )

        scored = _score_elements(elements, query)
        if not scored:
            # Surface the actual labels found so callers can debug
            sample_labels = [el.label for el in elements[:10] if el.label and not el.label.startswith("element_")]
            label_hint = (
                f" Labels found: {sample_labels[:8]}" if sample_labels
                else " (all element labels were empty — OCR may need improving)"
            )
            return VisionResult(
                success=False,
                error=f"No element matched '{query}' (threshold not met).{label_hint}",
                elements=elements[:top_k],
                provider=self.name,
            )

        best = scored[0]
        top  = scored[:top_k]

        logger.info(
            f"OmniParser best match for '{query}': {best}"
        )
        return VisionResult(
            success  = True,
            element  = best,
            elements = top,
            provider = self.name,
        )


# ── Scoring ──────────────────────────────────────────────────────────────────

_SCORE_THRESHOLD = 0.30   # minimum score to be considered a match

def _score_elements(
    elements: list[UIElement], query: str
) -> list[UIElement]:
    """Return elements sorted by match score (best first), above threshold.

    Scoring (mirrors the AX tool scorer for consistency):
      - Exact label match             → 1.0
      - Query is substring of label   → 0.85 × (len(query)/len(label))
      - Label is substring of query   → 0.80
      - Word-level F1 overlap         → up to 0.70
    """
    q = query.lower().strip()
    q_words = set(q.split())

    results: list[tuple[float, UIElement]] = []
    for el in elements:
        label = el.label.lower().strip()

        if q == label:
            score = 1.0
        elif q in label:
            score = 0.85 * (len(q) / max(len(label), 1))
        elif label in q:
            score = 0.80
        else:
            f_words = set(label.split())
            if q_words and f_words:
                precision = len(q_words & f_words) / len(q_words)
                recall    = len(q_words & f_words) / len(f_words)
                denom     = precision + recall
                score     = (2 * precision * recall / denom * 0.70) if denom else 0.0
            else:
                score = 0.0

        # Boost by model confidence
        score *= (0.5 + 0.5 * el.confidence)

        if score >= _SCORE_THRESHOLD:
            results.append((score, el))

    results.sort(key=lambda t: t[0], reverse=True)
    return [el for _, el in results]
