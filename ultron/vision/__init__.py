"""Vision layer — screen understanding via pluggable vision providers.

Public interface
----------------
    from ultron.vision import VisionService, UIElement, VisionResult

    svc = VisionService()
    result = svc.find_element(pil_image, "PHP Introduction link")
    if result.success:
        x, y = result.element.centre

Architecture
------------
VisionService is the single entry point for the rest of Ultron.
It owns a prioritised list of BaseVisionProvider implementations and
tries them in order until one succeeds.

Auto-discovery
--------------
Any module placed inside ultron/vision/ that contains a subclass of
BaseVisionProvider is discovered automatically at import time.
Adding a new provider requires zero changes to this file or to the
orchestrator.

Currently registered providers (in priority order):
  priority 20  — OmniParserProvider     (omniparser_provider.py)
                   YOLO detection + Florence-2 or OCR captioning.
                   Best when Florence-2 is available (torch≥2.4).
  priority 50  — ClaudeVisionProvider   (claude_provider.py)
                   Single Claude API call per query. Grounding only (no
                   bulk element detection). Accurate fallback when OCR
                   is unavailable (e.g. Intel Mac / no tesseract binary).

Future providers to drop in:
  - QwenVLProvider       (Qwen2.5-VL via Ollama)
  - TesseractOCRProvider (text-only fallback)
  - GroundingDINOProvider
"""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from pathlib import Path
from typing import Optional

from PIL import Image

from ultron.vision.base import BaseVisionProvider, UIElement, VisionResult

logger = logging.getLogger(__name__)

# ── Auto-discovery ─────────────────────────────────────────────────────────

def _discover_providers() -> list[type[BaseVisionProvider]]:
    """Import every module in ultron/vision/ and collect BaseVisionProvider subclasses."""
    found: list[type[BaseVisionProvider]] = []
    package_dir = Path(__file__).parent

    for _, module_name, _ in pkgutil.iter_modules([str(package_dir)]):
        if module_name.startswith("_"):
            continue  # skip __init__, __pycache__, etc.
        full_name = f"ultron.vision.{module_name}"
        try:
            module = importlib.import_module(full_name)
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseVisionProvider)
                    and obj is not BaseVisionProvider
                    and obj.__module__ == full_name  # defined here, not re-imported
                ):
                    found.append(obj)
        except Exception as e:
            logger.warning(f"Could not load vision module {full_name}: {e}")

    return found


# ── VisionService ─────────────────────────────────────────────────────────

class VisionService:
    """Orchestrates vision providers.

    The orchestrator (and everything else in Ultron) talks ONLY to this
    class — never to individual providers.  This satisfies Dependency
    Inversion: high-level code depends on the VisionService abstraction,
    not on OmniParserProvider or any concrete implementation.

    Usage
    -----
        svc = VisionService()                        # auto-discovers providers
        result = svc.find_element(img, "Next button")
        elements = svc.find_elements(img)            # full element map
        ok = svc.is_any_available()                  # quick health check

    Thread safety
    -------------
    VisionService is NOT thread-safe.  Use one instance per thread / process.
    The orchestrator is single-threaded so this is fine for now.
    """

    def __init__(
        self,
        providers: Optional[list[BaseVisionProvider]] = None,
        model_dir: Optional[Path] = None,
    ):
        """
        Args:
            providers: Explicit list of providers.  Pass None to auto-discover.
            model_dir: Override model weights directory for all providers that
                       accept a model_dir argument (e.g. OmniParserProvider).
        """
        if providers is not None:
            self._providers = providers
        else:
            self._providers = self._build_providers(model_dir)

        # Sort by priority (lower = tried first)
        self._providers.sort(key=lambda p: p.priority)

        available = [p.name for p in self._providers if p.is_available()]
        unavailable = [p.name for p in self._providers if not p.is_available()]
        logger.info(
            f"VisionService ready — available: {available or ['none']}, "
            f"unavailable: {unavailable or ['none']}"
        )

    # ── Setup ────────────────────────────────────────────────────────────────

    def _build_providers(
        self, model_dir: Optional[Path]
    ) -> list[BaseVisionProvider]:
        """Auto-discover provider classes and instantiate them."""
        provider_classes = _discover_providers()
        instances: list[BaseVisionProvider] = []

        for cls in provider_classes:
            try:
                # Pass model_dir if the constructor accepts it
                sig = inspect.signature(cls.__init__)
                if "model_dir" in sig.parameters and model_dir is not None:
                    instance = cls(model_dir=model_dir)
                else:
                    instance = cls()
                instances.append(instance)
                logger.debug(
                    f"Registered vision provider: {instance.name} "
                    f"(priority={instance.priority}, "
                    f"available={instance.is_available()})"
                )
            except Exception as e:
                logger.warning(f"Could not instantiate {cls.__name__}: {e}")

        return instances

    # ── Health ────────────────────────────────────────────────────────────────

    def is_any_available(self) -> bool:
        return any(p.is_available() for p in self._providers)

    def available_providers(self) -> list[str]:
        return [p.name for p in self._providers if p.is_available()]

    def status(self) -> str:
        """Human-readable status for CLI / logging."""
        lines = []
        for p in self._providers:
            avail = "✓" if p.is_available() else "✗"
            lines.append(f"  {avail} {p.name} (priority {p.priority})")
        return "Vision providers:\n" + "\n".join(lines)

    # ── Core API ──────────────────────────────────────────────────────────────

    def find_elements(self, image: Image.Image) -> list[UIElement]:
        """Return all interactive elements found by the first available provider.

        Tries providers in priority order.  Returns [] if none are available
        or if the best available provider finds nothing.
        """
        for provider in self._providers:
            if not provider.is_available():
                continue
            if not provider.supports_element_detection:
                continue
            try:
                elements = provider.find_elements(image)
                if elements:
                    logger.debug(
                        f"find_elements: {provider.name} returned "
                        f"{len(elements)} elements"
                    )
                    return elements
            except Exception as e:
                logger.warning(
                    f"find_elements: {provider.name} raised {e}, trying next"
                )
        return []

    def find_element(
        self,
        image:  Image.Image,
        query:  str,
        top_k:  int = 5,
    ) -> VisionResult:
        """Find the element best matching the query.

        Tries providers in priority order.  Returns the first successful
        result whose element confidence exceeds a minimum threshold.

        Args:
            image: PIL Image (RGB, logical pixel coordinates).
            query: Natural language description of the element.
            top_k: How many candidates to include in VisionResult.elements.

        Returns:
            VisionResult — check .success before using .element.
        """
        errors: list[str] = []

        for provider in self._providers:
            if not provider.is_available():
                continue
            if not provider.supports_grounding:
                continue
            try:
                result = provider.find_element(image, query, top_k=top_k)
                if result.success and result.element is not None:
                    logger.info(
                        f"find_element '{query}': matched by {provider.name} → "
                        f"{result.element}"
                    )
                    return result
                errors.append(f"{provider.name}: {result.error}")
            except Exception as e:
                logger.warning(f"find_element: {provider.name} raised {e}")
                errors.append(f"{provider.name}: {e}")

        return VisionResult(
            success=False,
            error=f"No provider found '{query}'. Details: {'; '.join(errors)}",
        )

    def find_element_and_click(
        self,
        image:       Image.Image,
        query:       str,
        click_fn=None,
    ) -> tuple[bool, str]:
        """Find an element and execute a click at its centre.

        Args:
            image:    PIL screenshot in logical pixel coordinates.
            query:    Natural language description of the element.
            click_fn: Callable(x, y) -> None that performs the actual click.
                      Defaults to pyautogui.click if not provided.

        Returns:
            (success, message)
        """
        result = self.find_element(image, query)
        if not result.success or result.element is None:
            return False, result.error

        elem   = result.element
        cx, cy = elem.centre

        if click_fn is None:
            try:
                import pyautogui
                click_fn = pyautogui.click
            except ImportError:
                return False, "pyautogui not installed — cannot click"

        try:
            click_fn(cx, cy)
            msg = (
                f"Clicked '{query}' → [{elem.role}] '{elem.label}' "
                f"at ({cx},{cy}) via {elem.provider}"
            )
            logger.info(msg)
            return True, msg
        except Exception as e:
            return False, f"Click at ({cx},{cy}) failed: {e}"


# ── Module-level singleton factory ────────────────────────────────────────────
# Lazy singleton — created once on first call to get_vision_service()

_service_instance: Optional[VisionService] = None

def get_vision_service(model_dir: Optional[Path] = None) -> VisionService:
    """Return the shared VisionService singleton.

    The first call creates and initialises the service (auto-discovering
    providers).  Subsequent calls return the same instance.

    Pass model_dir only on the first call — ignored on subsequent calls.
    """
    global _service_instance
    if _service_instance is None:
        _service_instance = VisionService(model_dir=model_dir)
    return _service_instance


# ── Public re-exports ─────────────────────────────────────────────────────────

__all__ = [
    "VisionService",
    "get_vision_service",
    "BaseVisionProvider",
    "UIElement",
    "VisionResult",
]
