"""macOS Accessibility API tool for exact UI element location and clicking.

Why this exists
---------------
Claude's vision model estimates coordinates from screenshots with ~20-50px
error.  The macOS Accessibility (AX) API returns the EXACT bounding box of
every UI element directly from the OS — zero estimation, zero error.

How it works
------------
1. Query the AX tree of the frontmost (or named) application.
2. Walk the tree looking for elements that match a natural-language description
   by comparing AXTitle, AXDescription, AXValue, AXLabel, AXRoleDescription,
   and AXHelp against the query.
3. Return the element's AXFrame (x, y, w, h) in screen coordinates.
4. Click the centre of that frame with pyautogui.

Training data side-effect
--------------------------
Every successful find is logged to ultron_data/training_data/ax_labels.jsonl:
  {screenshot_path, query, bbox, app, role, timestamp}
This builds a labelled dataset for fine-tuning a local grounding model.

Requires
--------
  pip install atomacos          # Python wrapper for macOS AX API
  macOS only (Darwin)

Accessibility permissions
--------------------------
The first time this runs macOS will ask for Accessibility permission.
Go to: System Preferences → Privacy & Security → Accessibility → add Terminal
(or whichever app is running Ultron).
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# pyautogui is imported lazily inside click() to avoid import-time crashes
# if pygetwindow (a transitive dep) has issues on older macOS builds.

logger = logging.getLogger(__name__)

# ── Result type ──────────────────────────────────────────────────────────────

@dataclass
class AXElement:
    """A located UI element with its screen bounding box."""
    query:        str
    app:          str
    role:         str
    title:        str
    description:  str
    # Screen coordinates (logical pixels, matches pyautogui space)
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    @property
    def centre(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def __str__(self) -> str:
        cx, cy = self.centre
        return (
            f'[{self.role}] "{self.title or self.description}" '
            f'bbox=({self.x},{self.y},{self.w},{self.h}) centre=({cx},{cy})'
        )


@dataclass
class AXResult:
    success:  bool
    element:  Optional[AXElement] = None
    error:    str = ""
    matches:  list[AXElement] = field(default_factory=list)


# ── Scoring helpers ───────────────────────────────────────────────────────────

def _score(element, query: str) -> float:
    """Score how well an AX element matches a natural-language query.

    Returns 0.0–1.0.  Higher = better match.

    Tie-breaking strategy:
    - Exact match                → 1.0
    - Query is substring of field → 0.85, scaled down by how much longer the
      field is (so "PHP Introduction" beats "PHP Introduction link" when
      searching for "PHP Introduction")
    - Field is substring of query → 0.80
    - Word-level overlap          → proportional * 0.7
    """
    q = query.lower().strip()
    fields = []
    try:
        for attr in ("AXTitle", "AXDescription", "AXValue",
                     "AXLabel", "AXRoleDescription", "AXHelp", "AXPlaceholderValue"):
            val = getattr(element, attr, None)
            if val and isinstance(val, str):
                fields.append(val.lower().strip())
    except Exception:
        return 0.0

    best = 0.0
    for f in fields:
        if not f:
            continue
        if q == f:
            return 1.0                              # exact match → top score

        if q in f:
            # Penalise proportionally to how much extra text the field has.
            # e.g. query="PHP Introduction", field="PHP Introduction" → 0.85
            #      query="PHP Introduction", field="PHP Introduction Tutorial" → ~0.79
            ratio = len(q) / max(len(f), 1)
            best = max(best, 0.85 * (0.5 + 0.5 * ratio))

        if f in q:
            best = max(best, 0.80)

        # Word-level overlap (handles partial word matches, word reordering)
        q_words = set(q.split())
        f_words = set(f.split())
        if q_words and f_words:
            # Precision: fraction of query words found in field
            precision = len(q_words & f_words) / len(q_words)
            # Recall: fraction of field words matched by query
            recall    = len(q_words & f_words) / len(f_words)
            # F1-like blend, scaled to 0.7 ceiling
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
                best = max(best, f1 * 0.7)

    return best


def _is_interactive(element) -> bool:
    """Return True for roles that are normally clickable / focusable."""
    try:
        role = (getattr(element, "AXRole", "") or "").lower()
    except Exception:
        return False
    interactive = {
        "axbutton", "axlink", "axcheckbox", "axradiobutton",
        "axmenuitem", "axmenu", "axpopupbutton", "axcombobox",
        "axtextfield", "axtextarea", "axsearchfield",
        "axslider", "axsegmentedcontrol", "axtab", "axtabgroup",
        "axcell", "axrow", "axstatictextpicker", "aximage",
    }
    return role in interactive


def _get_frame(element) -> Optional[tuple[int, int, int, int]]:
    """Return (x, y, w, h) for an element, or None if unavailable."""
    try:
        pos  = getattr(element, "AXPosition", None)
        size = getattr(element, "AXSize",     None)
        if pos is None or size is None:
            return None
        # atomacos returns CGPoint / CGSize — access via .x/.y/.width/.height
        # or via index depending on version
        try:
            x, y = int(pos.x), int(pos.y)
            w, h = int(size.width), int(size.height)
        except AttributeError:
            x, y = int(pos[0]), int(pos[1])
            w, h = int(size[0]), int(size[1])
        if w <= 0 or h <= 0:
            return None
        return x, y, w, h
    except Exception:
        return None


# ── Tree walker ──────────────────────────────────────────────────────────────

def _walk(root, max_depth: int = 12, max_elements: int = 8000):
    """Iterative BFS walk of the AX tree — yields every element.

    Uses an explicit queue instead of recursion so we never hit Python's
    default recursion limit (1000) or cause a PyObjC segfault on deep
    Chrome web-content trees.

    Args:
        root:         The root AX element (app reference or any element).
        max_depth:    Do not descend beyond this depth.  Default 12.
        max_elements: Hard cap on total elements yielded.  Default 8000.
                      Chrome pages can have 50k+ AX nodes; we stop early
                      to stay fast.
    """
    # Queue entries: (element, depth)
    queue: list = [(root, 0)]
    seen = 0

    while queue and seen < max_elements:
        el, depth = queue.pop(0)   # BFS — breadth-first keeps high-value nodes first
        yield el
        seen += 1

        if depth >= max_depth:
            continue

        try:
            children = getattr(el, "AXChildren", None) or []
            for child in children:
                queue.append((child, depth + 1))
        except Exception:
            pass


# ── Public API ───────────────────────────────────────────────────────────────

class AccessibilityTool:
    """Locate and click UI elements via macOS Accessibility API."""

    # Minimum score to consider a match
    SCORE_THRESHOLD = 0.45

    def __init__(self, training_log_dir: Optional[str] = None):
        self._log_dir = Path(training_log_dir) if training_log_dir else None
        self._ax_available: Optional[bool] = None   # lazy-checked

    # ── Availability ─────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if atomacos is importable and we're on macOS."""
        if platform.system() != "Darwin":
            return False
        if self._ax_available is None:
            try:
                import atomacos  # noqa: F401
                self._ax_available = True
            except ImportError:
                self._ax_available = False
        return self._ax_available

    def availability_message(self) -> str:
        if platform.system() != "Darwin":
            return "Accessibility API is macOS-only."
        return (
            "atomacos not installed. Run:\n"
            "  pip install atomacos\n"
            "Then grant Accessibility permission to your terminal:\n"
            "  System Settings → Privacy & Security → Accessibility"
        )

    # ── Find ─────────────────────────────────────────────────────────────────

    def find(
        self,
        query: str,
        app: Optional[str] = None,
        role_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> AXResult:
        """Find UI elements matching a natural-language query.

        Args:
            query:       Natural language description, e.g. "PHP Introduction link"
            app:         App name or bundle ID.  None = frontmost app.
            role_filter: Optional AX role to restrict search, e.g. "AXLink"
            top_k:       Return at most this many candidates

        Returns:
            AXResult with the best match in .element and all candidates in .matches
        """
        if not self.is_available():
            return AXResult(success=False, error=self.availability_message())

        try:
            import atomacos
        except ImportError:
            return AXResult(success=False, error=self.availability_message())

        # Get the application reference (prefer Chrome over frontmost)
        try:
            ax_app, app_name = self._resolve_app(atomacos, app)
        except Exception as e:
            return AXResult(success=False, error=f"Cannot get app reference: {e}")

        # Walk the AX tree and score every element
        candidates: list[tuple[float, AXElement]] = []

        try:
            for el in _walk(ax_app, max_depth=12, max_elements=8000):
                if role_filter:
                    try:
                        if getattr(el, "AXRole", "") != role_filter:
                            continue
                    except Exception:
                        continue

                score = _score(el, query)
                if score < self.SCORE_THRESHOLD:
                    continue

                frame = _get_frame(el)
                if frame is None:
                    continue

                x, y, w, h = frame
                try:
                    role  = getattr(el, "AXRole",        "") or ""
                    title = getattr(el, "AXTitle",        "") or ""
                    desc  = getattr(el, "AXDescription",  "") or ""
                except Exception:
                    role = title = desc = ""

                elem = AXElement(
                    query=query, app=app_name,
                    role=role, title=title, description=desc,
                    x=x, y=y, w=w, h=h,
                )
                candidates.append((score, elem))
        except Exception as e:
            logger.warning(f"AX tree walk error: {e}")

        if not candidates:
            return AXResult(
                success=False,
                error=f"No element found matching '{query}' in {app_name}",
            )

        # Sort by score descending, deduplicate by centre
        candidates.sort(key=lambda t: t[0], reverse=True)
        seen_centres: set[tuple] = set()
        unique: list[AXElement] = []
        for _, elem in candidates:
            c = elem.centre
            if c not in seen_centres:
                seen_centres.add(c)
                unique.append(elem)
            if len(unique) >= top_k:
                break

        best = unique[0]
        logger.info(f"AX find '{query}': best match {best}")
        return AXResult(success=True, element=best, matches=unique)

    # ── Click ─────────────────────────────────────────────────────────────────

    # Bundle IDs tried (in order) when no app is specified and we want a browser
    _BROWSER_BUNDLE_IDS = [
        "com.google.Chrome",
        "org.mozilla.firefox",
        "com.apple.Safari",
    ]

    def _resolve_app(self, atomacos_mod, app: Optional[str]):
        """Return (ax_app, app_name).

        Resolution order:
        1. If `app` is given → try bundle ID, then localised name.
        2. If `app` is None → try Chrome/Firefox/Safari by bundle ID.
        3. Last resort → getFrontmostApp().

        This ensures we target the right app even when the terminal
        (running Ultron) is the OS-frontmost window.
        """
        if app:
            for getter in (
                lambda: atomacos_mod.getAppRefByBundleId(app),
                lambda: atomacos_mod.getAppRefByLocalizedName(app),
            ):
                try:
                    ax_app = getter()
                    name = getattr(ax_app, "AXTitle", None) or app
                    return ax_app, name
                except Exception:
                    pass
            raise RuntimeError(f"Cannot get app reference for '{app}'")

        # No app specified — prefer a known browser over the frontmost window
        for bundle_id in self._BROWSER_BUNDLE_IDS:
            try:
                ax_app = atomacos_mod.getAppRefByBundleId(bundle_id)
                name = getattr(ax_app, "AXTitle", None) or bundle_id
                logger.debug(f"Using browser app: {name} ({bundle_id})")
                return ax_app, name
            except Exception:
                pass

        # Fall back to whatever is frontmost
        ax_app = atomacos_mod.getFrontmostApp()
        name = getattr(ax_app, "AXTitle", None) or "frontmost"
        return ax_app, name

    def click(
        self,
        query: str,
        app: Optional[str] = None,
        role_filter: Optional[str] = None,
        screenshot_path: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Find and click the best matching element.

        Clicking strategy (in priority order):
        1. Native AX Press() action — zero pyautogui / pygetwindow dependency.
        2. pyautogui coordinate click — fallback if AX Press raises an error.

        Returns (success, message).
        Logs to training data if a screenshot_path is provided.
        """
        try:
            return self._click_impl(query, app, role_filter, screenshot_path)
        except Exception as e:
            # Catch any unhandled exception (including PyObjC errors) so we
            # never crash the entire orchestrator process.
            logger.error(f"ax_click unhandled exception: {e}", exc_info=True)
            return False, f"ax_click internal error: {e}"

    def _click_impl(
        self,
        query: str,
        app: Optional[str],
        role_filter: Optional[str],
        screenshot_path: Optional[str],
    ) -> tuple[bool, str]:
        """Internal implementation — wrapped by click() for safety."""
        if not self.is_available():
            return False, self.availability_message()

        try:
            import atomacos
        except ImportError:
            return False, self.availability_message()

        # Resolve the target application
        try:
            ax_app, app_name = self._resolve_app(atomacos, app)
        except Exception as e:
            return False, f"Cannot get app reference: {e}"

        logger.info(f"ax_click: searching '{query}' in '{app_name}'")

        # Walk the AX tree (iterative, capped) keeping the raw element ref for Press()
        best_score: float = 0.0
        best_el = None
        best_frame: Optional[tuple[int, int, int, int]] = None
        best_role = best_title = best_desc = ""

        try:
            for el in _walk(ax_app, max_depth=12, max_elements=8000):
                if role_filter:
                    try:
                        if getattr(el, "AXRole", "") != role_filter:
                            continue
                    except Exception:
                        continue

                score = _score(el, query)
                if score < self.SCORE_THRESHOLD:
                    continue

                frame = _get_frame(el)
                if frame is None:
                    continue

                if score > best_score:
                    best_score = score
                    best_el = el
                    best_frame = frame
                    try:
                        best_role  = getattr(el, "AXRole",        "") or ""
                        best_title = getattr(el, "AXTitle",        "") or ""
                        best_desc  = getattr(el, "AXDescription",  "") or ""
                    except Exception:
                        best_role = best_title = best_desc = ""

                    # Perfect match — stop early
                    if best_score >= 1.0:
                        break
        except Exception as e:
            logger.warning(f"AX tree walk error: {e}")

        if best_el is None or best_frame is None:
            return False, (
                f"No element found matching '{query}' in '{app_name}'. "
                f"Tip: call ax_list_elements() to see available element labels."
            )

        x, y, w, h = best_frame
        cx, cy = x + w // 2, y + h // 2
        logger.info(f"Best match (score={best_score:.2f}): [{best_role}] '{best_title or best_desc}' at ({cx},{cy})")

        elem = AXElement(
            query=query, app=app_name,
            role=best_role, title=best_title, description=best_desc,
            x=x, y=y, w=w, h=h,
        )

        # ── Strategy 1: native AX Press action ──────────────────────────────
        ax_pressed = False
        try:
            best_el.Press()
            ax_pressed = True
            logger.info(f"AX Press() succeeded for '{query}'")
        except AttributeError:
            # Some elements expose AXPress as the action name instead
            try:
                best_el.AXPress()
                ax_pressed = True
                logger.info(f"AXPress() succeeded for '{query}'")
            except Exception:
                pass
        except Exception as e:
            logger.debug(f"AX Press() failed ({e}), falling back to pyautogui")

        # ── Strategy 2: pyautogui coordinate click (fallback) ────────────────
        if not ax_pressed:
            try:
                import pyautogui as _pag
                _pag.moveTo(cx, cy, duration=0.15)
                time.sleep(0.08)
                _pag.click(cx, cy)
                logger.info(f"pyautogui click at ({cx},{cy}) for '{query}'")
            except Exception as e:
                return False, f"Both AX Press and pyautogui click failed for '{query}': {e}"

        msg = (
            f"Clicked '{query}' → {elem.role} '{elem.title or elem.description}' "
            f"at ({cx},{cy})"
            + (" [AX Press]" if ax_pressed else " [pyautogui]")
        )
        logger.info(msg)

        # Log training data
        if screenshot_path or self._log_dir:
            self._log_training(elem, screenshot_path)

        return True, msg

    # ── Training data logger ──────────────────────────────────────────────────

    def _log_training(self, elem: AXElement, screenshot_path: Optional[str] = None):
        """Append a labelled example to the training JSONL log."""
        if self._log_dir is None:
            return
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            log_file = self._log_dir / "ax_labels.jsonl"

            record = {
                "timestamp":       datetime.now(timezone.utc).isoformat(),
                "query":           elem.query,
                "app":             elem.app,
                "role":            elem.role,
                "title":           elem.title,
                "description":     elem.description,
                "bbox":            list(elem.bbox),
                "centre":          list(elem.centre),
                "screenshot_path": screenshot_path or "",
            }
            with open(log_file, "a") as f:
                f.write(json.dumps(record) + "\n")

            logger.debug(f"Training record logged → {log_file}")
        except Exception as e:
            logger.warning(f"Failed to log training data: {e}")

    # ── List all elements ─────────────────────────────────────────────────────

    def list_elements(
        self,
        app: Optional[str] = None,
        filter_text: str = "",
        interactive_only: bool = True,
    ) -> str:
        """Return a human-readable table of all AX elements in the app.

        Useful for discovering what's on screen before calling find().
        """
        if not self.is_available():
            return self.availability_message()

        try:
            import atomacos
        except ImportError:
            return self.availability_message()

        try:
            if app:
                try:
                    ax_app = atomacos.getAppRefByBundleId(app)
                except Exception:
                    ax_app = atomacos.getAppRefByLocalizedName(app)
            else:
                ax_app = atomacos.getFrontmostApp()
        except Exception as e:
            return f"Cannot get app reference: {e}"

        rows: list[tuple[str, str, str, str]] = []
        fl = filter_text.lower()

        try:
            for el in _walk(ax_app):
                if interactive_only and not _is_interactive(el):
                    continue
                frame = _get_frame(el)
                if frame is None:
                    continue
                x, y, w, h = frame
                try:
                    role  = (getattr(el, "AXRole",        "") or "")
                    title = (getattr(el, "AXTitle",        "") or "")
                    desc  = (getattr(el, "AXDescription",  "") or "")
                except Exception:
                    continue
                label = title or desc
                if not label:
                    continue
                if fl and fl not in label.lower() and fl not in role.lower():
                    continue
                rows.append((role, label[:60], f"({x},{y})", f"{w}×{h}"))
        except Exception as e:
            return f"AX tree walk error: {e}"

        if not rows:
            return "No elements found" + (f" matching '{filter_text}'" if filter_text else "")

        lines = [f"{'Role':<30} {'Label':<62} {'Position':<14} Size"]
        lines.append("-" * 120)
        for role, label, pos, size in rows[:100]:
            lines.append(f"{role:<30} {label:<62} {pos:<14} {size}")
        if len(rows) > 100:
            lines.append(f"... {len(rows)-100} more. Use filter= to narrow down.")
        return "\n".join(lines)
