"""ultron/doctor.py — System health check for Ultron.

Run via:
    ultron doctor
    ultron doctor --fix        # open relevant System Settings panels automatically
    ultron doctor --verbose    # show extra detail on each check
"""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Result model
# ──────────────────────────────────────────────────────────────────────────────

class Status(str, Enum):
    OK      = "ok"
    WARN    = "warn"
    FAIL    = "fail"
    SKIP    = "skip"       # check not relevant on this platform


@dataclass
class CheckResult:
    name:    str
    status:  Status
    message: str
    detail:  str = ""                  # shown only in --verbose mode
    fix_cmd: str = ""                  # shell command or URL to open to fix the issue


@dataclass
class DoctorReport:
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult):
        self.checks.append(result)

    def ok(self, name: str, message: str, detail: str = "") -> CheckResult:
        r = CheckResult(name, Status.OK, message, detail)
        self.checks.append(r)
        return r

    def warn(self, name: str, message: str, detail: str = "", fix_cmd: str = "") -> CheckResult:
        r = CheckResult(name, Status.WARN, message, detail, fix_cmd)
        self.checks.append(r)
        return r

    def fail(self, name: str, message: str, detail: str = "", fix_cmd: str = "") -> CheckResult:
        r = CheckResult(name, Status.FAIL, message, detail, fix_cmd)
        self.checks.append(r)
        return r

    def skip(self, name: str, message: str) -> CheckResult:
        r = CheckResult(name, Status.SKIP, message)
        self.checks.append(r)
        return r

    @property
    def n_ok(self)   -> int: return sum(1 for c in self.checks if c.status == Status.OK)
    @property
    def n_warn(self) -> int: return sum(1 for c in self.checks if c.status == Status.WARN)
    @property
    def n_fail(self) -> int: return sum(1 for c in self.checks if c.status == Status.FAIL)
    @property
    def passed(self) -> bool: return self.n_fail == 0


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

BUNDLE_ID  = "com.ultron.agent"
APP_NAME   = "Ultron"

def _is_mac() -> bool:
    return platform.system() == "Darwin"

def _is_linux() -> bool:
    return platform.system() == "Linux"

def _find_app_bundle() -> Optional[Path]:
    """Return the path to Ultron.app if it exists on disk, else None.

    Checks:
      1. ~/Applications/Ultron.app
      2. /Applications/Ultron.app
      3. Project root (next to this file) — dev mode
    """
    candidates = [
        Path.home() / "Applications" / f"{APP_NAME}.app",
        Path("/Applications") / f"{APP_NAME}.app",
        Path(__file__).parent.parent / f"{APP_NAME}.app",  # project root
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

def _running_inside_app_bundle() -> bool:
    """Return True if the current Python process was launched from Ultron.app."""
    exe = Path(sys.executable).resolve()
    # Check if the executable path contains Ultron.app
    return f"{APP_NAME}.app" in str(exe)

def _get_host_app_name() -> str:
    """Best-effort detection of which app macOS will attribute TCC requests to."""
    if not _is_mac():
        return "n/a"
    try:
        # Walk up from our Python executable to find the enclosing .app bundle
        exe = Path(sys.executable).resolve()
        for parent in exe.parents:
            if parent.suffix == ".app":
                return parent.name
        # If no .app found, look at the parent process name
        ppid = os.getppid()
        result = subprocess.run(
            ["ps", "-p", str(ppid), "-o", "comm="],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode == 0:
            return result.stdout.strip().split("/")[-1]
    except Exception:
        pass
    return "unknown"

def _pkg_version(pkg: str) -> Optional[str]:
    """Return installed package version or None."""
    try:
        import importlib.metadata as meta
        return meta.version(pkg)
    except Exception:
        return None

def _can_import(module: str) -> bool:
    """Return True if the module can be imported."""
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────────────────
# macOS Permission checks
# ──────────────────────────────────────────────────────────────────────────────

def _check_macos_accessibility() -> tuple[bool | None, str]:
    """Check Accessibility permission on macOS.

    Uses osascript: if the OS blocks it, the stderr will say 'not allowed
    assistive access'. Returns (granted, message).
    None = could not determine.
    """
    try:
        result = subprocess.run(
            ["osascript", "-e",
             'tell application "System Events" to get name of first process'],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return True, "Granted"
        stderr = (result.stderr or "").lower()
        if "not allowed" in stderr or "assistive" in stderr or "1743" in stderr:
            return False, "Not granted"
        # Unknown return code — be conservative
        return None, f"Uncertain (exit {result.returncode}): {result.stderr.strip()}"
    except FileNotFoundError:
        return None, "osascript not found (non-macOS?)"
    except subprocess.TimeoutExpired:
        return None, "osascript timed out"
    except Exception as e:
        return None, f"Error: {e}"


def _check_macos_screen_recording() -> tuple[bool | None, str]:
    """Check Screen Recording permission on macOS.

    Uses CoreGraphics CGPreflightScreenCaptureAccess() — available macOS 10.15+.
    Returns (granted, message).
    """
    try:
        import ctypes
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        granted: bool = cg.CGPreflightScreenCaptureAccess()
        return granted, "Granted" if granted else "Not granted"
    except OSError:
        pass
    except Exception:
        pass

    # Fallback: take a tiny screenshot and check if it's uniformly black
    try:
        import pyautogui
        from PIL import Image
        img = pyautogui.screenshot(region=(0, 0, 10, 10))
        pixels = list(img.getdata())
        # If ALL pixels are (0, 0, 0), screen recording is blocked
        if all(p == (0, 0, 0) for p in pixels):
            return False, "Not granted (screenshot returned black pixels)"
        return True, "Granted (screenshot pixels non-black)"
    except Exception as e:
        return None, f"Could not determine: {e}"


def _check_macos_input_monitoring() -> tuple[bool | None, str]:
    """Check Input Monitoring permission (needed for keyboard logging on macOS 10.15+).

    There is no clean programmatic API. We test by trying a no-op pyautogui
    key event and catching the CGError that macOS raises when blocked.
    """
    try:
        # Just checking if pyautogui can query the key state — doesn't actually press
        import pyautogui
        # position() is safe and doesn't require input monitoring
        pyautogui.position()
        # Actually Input Monitoring is required for _reading_ keys; typing (key send)
        # requires Accessibility. We report this as a best-effort check.
        return True, "pyautogui accessible (Accessibility covers keyboard send)"
    except Exception as e:
        return None, f"Could not verify: {e}"


# ──────────────────────────────────────────────────────────────────────────────
# Individual check functions
# ──────────────────────────────────────────────────────────────────────────────

def check_python(report: DoctorReport):
    ver = sys.version_info
    version_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if ver >= (3, 10):
        report.ok("Python version", f"{version_str} ✓")
    else:
        report.fail(
            "Python version",
            f"{version_str} — requires Python ≥ 3.10",
            fix_cmd="brew install python@3.11",
        )


def check_platform(report: DoctorReport):
    system  = platform.system()
    machine = platform.machine()
    release = platform.release()
    report.ok("Platform", f"{system} {release} ({machine})")


def check_packages(report: DoctorReport):
    """Check required and optional Python packages."""

    groups = [
        # (group_label, [(import_name, pip_name, required)])
        ("Core", [
            ("typer",            "typer",               True),
            ("rich",             "rich",                True),
            ("dotenv",           "python-dotenv",       True),
        ]),
        ("Ingestors", [
            ("fitz",             "PyMuPDF",             True),
            ("pdfplumber",       "pdfplumber",          False),
            ("docx",             "python-docx",         False),
            ("bs4",              "beautifulsoup4",      False),
            ("httpx",            "httpx",               False),
            ("pytesseract",      "pytesseract",         False),
            ("PIL",              "Pillow",              True),
            ("trafilatura",      "trafilatura",         False),
        ]),
        ("Embeddings & Vector DB", [
            ("sentence_transformers", "sentence-transformers", True),
            ("chromadb",         "chromadb",            True),
        ]),
        ("LLM Providers", [
            ("anthropic",        "anthropic",           False),   # at least one required
            ("ollama",           "ollama",              False),
        ]),
        ("Desktop Automation", [
            ("pyautogui",        "pyautogui",           True),
            ("pyperclip",        "pyperclip",           False),
            ("cv2",              "opencv-python",       False),
            ("atomacos",         "atomacos",            False),   # macOS only
        ]),
        ("Vision (OmniParser)", [
            ("torch",            "torch",               False),
            ("ultralytics",      "ultralytics",         False),
            ("transformers",     "transformers",        False),
            ("huggingface_hub",  "huggingface_hub",     False),
        ]),
    ]

    llm_available = False

    for group_name, pkgs in groups:
        for import_name, pip_name, required in pkgs:
            importable = _can_import(import_name)
            ver        = _pkg_version(pip_name)
            installed  = ver is not None          # metadata present even if import fails
            label      = f"[{group_name}] {pip_name}"
            ver_str    = f" ({ver})" if ver else ""

            # Track LLM availability
            if pip_name in ("anthropic", "ollama") and importable:
                llm_available = True

            if importable:
                report.ok(label, f"installed{ver_str}")
            elif installed:
                # Package is on disk but its import raises (e.g. dependency version
                # conflict).  Report as a warning rather than MISSING — a fallback
                # path may still be functional (e.g. ONNX embedder when torch < 2.4).
                report.warn(
                    label,
                    f"installed{ver_str} but not importable — dependency conflict "
                    f"(e.g. requires a newer PyTorch)",
                    fix_cmd=f"pip install --upgrade {pip_name}",
                )
            elif required:
                report.fail(
                    label,
                    f"MISSING — required",
                    fix_cmd=f"pip install {pip_name}",
                )
            else:
                report.warn(
                    label,
                    "not installed (optional)",
                    fix_cmd=f"pip install {pip_name}",
                )

    # Ensure at least one LLM provider exists
    if not llm_available:
        report.fail(
            "[LLM Providers] at least one required",
            "Neither 'anthropic' nor 'ollama' is installed",
            fix_cmd="pip install anthropic",
        )


def check_config(report: DoctorReport):
    """Check .env / environment variable configuration."""
    from ultron.config import UltronConfig

    provider = UltronConfig.LLM_PROVIDER
    report.ok("LLM_PROVIDER", provider)

    if provider == "claude":
        key = UltronConfig.ANTHROPIC_API_KEY
        if key and key != "your-anthropic-api-key-here" and len(key) > 10:
            report.ok("ANTHROPIC_API_KEY", "set ✓ (hidden)")
        else:
            report.fail(
                "ANTHROPIC_API_KEY",
                "not set or still placeholder",
                detail="Edit your .env file and set ANTHROPIC_API_KEY=sk-ant-...",
                fix_cmd="open .env",
            )

    elif provider == "openai":
        key = UltronConfig.OPENAI_API_KEY
        if key and len(key) > 10:
            report.ok("OPENAI_API_KEY", "set ✓ (hidden)")
        else:
            report.fail(
                "OPENAI_API_KEY",
                "not set",
                fix_cmd="open .env",
            )

    elif provider == "ollama":
        report.ok("OLLAMA_HOST", UltronConfig.OLLAMA_HOST)
        report.ok("OLLAMA_MODEL", UltronConfig.OLLAMA_MODEL)

    # Embedding
    report.ok("EMBEDDING_MODEL", UltronConfig.EMBEDDING_MODEL)

    # Data dirs
    chroma_dir = Path(UltronConfig.CHROMA_PERSIST_DIR)
    screenshot_dir = Path(UltronConfig.TOOLS_SCREENSHOT_DIR)
    for d, label in [(chroma_dir.parent, "ultron_data/"), (chroma_dir, "chroma_db/"), (screenshot_dir, "screenshots/")]:
        if d.exists():
            report.ok(f"Dir: {label}", f"exists at {d}")
        else:
            report.warn(
                f"Dir: {label}",
                f"not created yet ({d})",
                detail="Will be auto-created on first use.",
            )


def check_app_bundle(report: DoctorReport):
    """Check whether Ultron is running as a recognised macOS app bundle.

    This matters because macOS TCC (Transparency, Consent, and Control)
    attributes Accessibility and Screen Recording permission requests to the
    *host app* — Terminal.app, VS Code, iTerm2, etc. — not to Ultron itself.

    When Ultron.app is installed and used as the launcher, macOS shows
    "Ultron" in System Settings and the permission is granted once for all
    terminals.
    """
    if not _is_mac():
        report.skip("App bundle (macOS identity)", "Not on macOS — skipped")
        return

    in_bundle = _running_inside_app_bundle()
    bundle    = _find_app_bundle()
    host      = _get_host_app_name()

    if in_bundle:
        report.ok(
            "App bundle (macOS identity)",
            f"Running inside {APP_NAME}.app ✓  — permissions are attributed to Ultron",
        )
        return

    # Not running from the bundle — check if it's been built/installed at all
    if bundle:
        report.warn(
            "App bundle (macOS identity)",
            f"Ultron.app found at {bundle} but not used to launch — "
            f"macOS sees '{host}' for permissions",
            detail=(
                f"You're running Ultron from inside '{host}', so macOS will ask "
                f"'{host}' for Accessibility/Screen Recording, not Ultron.\n\n"
                f"To fix: launch Ultron via the app bundle instead of your terminal.\n"
                f"  open {bundle}\n\n"
                f"Or for CLI use, keep granting permissions to your terminal — "
                f"it works, just requires a grant per terminal app."
            ),
            fix_cmd=f"open {bundle}",
        )
    else:
        report.fail(
            "App bundle (macOS identity)",
            f"Ultron.app not found — macOS sees '{host}' for permissions",
            detail=(
                f"Without Ultron.app, every terminal you use (Terminal, iTerm2, VS Code…) "
                f"needs its own Accessibility and Screen Recording permission grant.\n\n"
                f"Fix: run the app bundle creator:\n"
                f"  python create_app_bundle.py --install\n\n"
                f"This creates Ultron.app in ~/Applications/ so macOS shows 'Ultron' "
                f"in System Settings and you grant permissions exactly once."
            ),
            fix_cmd="python create_app_bundle.py --install",
        )


def check_macos_permissions(report: DoctorReport):
    """macOS-specific permission checks."""
    if not _is_mac():
        report.skip("macOS permissions", "Not on macOS — skipped")
        return

    # Determine which entity will receive the permission grant so we can
    # give accurate fix instructions (Ultron.app vs the host terminal).
    in_bundle = _running_inside_app_bundle()
    bundle    = _find_app_bundle()
    host      = _get_host_app_name()

    if in_bundle:
        target_name = f"{APP_NAME}.app"
        target_hint = "add Ultron to the list"
    elif bundle:
        target_name = host
        target_hint = f"add '{host}' (or Ultron.app) to the list"
    else:
        target_name = host
        target_hint = f"add '{host}' to the list (run create_app_bundle.py to fix permanently)"

    # ── Accessibility ──────────────────────────────────────────────────────
    granted, msg = _check_macos_accessibility()
    if granted is True:
        report.ok(
            "macOS: Accessibility",
            "Granted ✓  (keyboard, mouse, atomacos)",
        )
    elif granted is False:
        report.fail(
            "macOS: Accessibility",
            f"NOT granted — macOS sees '{target_name}' as the requester",
            detail=(
                f"Required for: pyautogui keyboard & mouse, atomacos AX API.\n\n"
                f"Fix: System Settings → Privacy & Security → Accessibility\n"
                f"     → {target_hint}\n\n"
                f"Permanent fix (grant once for all terminals):\n"
                f"     python create_app_bundle.py --install\n"
                f"     Then add Ultron.app to the Accessibility list."
            ),
            fix_cmd=(
                "open 'x-apple.systempreferences:com.apple.preference.security"
                "?Privacy_Accessibility'"
            ),
        )
    else:
        report.warn(
            "macOS: Accessibility",
            f"Could not determine ({msg})",
            detail=f"Manually verify: System Settings → Privacy & Security → Accessibility → {target_hint}",
        )

    # ── Screen Recording ───────────────────────────────────────────────────
    granted, msg = _check_macos_screen_recording()
    if granted is True:
        report.ok(
            "macOS: Screen Recording",
            "Granted ✓  (screenshots, vision agent)",
        )
    elif granted is False:
        report.fail(
            "macOS: Screen Recording",
            f"NOT granted — macOS sees '{target_name}' as the requester",
            detail=(
                f"Required for: ultron tools screenshot, vision agent, OmniParser.\n\n"
                f"Fix: System Settings → Privacy & Security → Screen & System Audio Recording\n"
                f"     → {target_hint}\n\n"
                f"Permanent fix (grant once for all terminals):\n"
                f"     python create_app_bundle.py --install\n"
                f"     Then add Ultron.app to the Screen Recording list."
            ),
            fix_cmd=(
                "open 'x-apple.systempreferences:com.apple.preference.security"
                "?Privacy_ScreenCapture'"
            ),
        )
    else:
        report.warn(
            "macOS: Screen Recording",
            f"Could not determine ({msg})",
            detail=f"Manually verify: System Settings → Privacy & Security → Screen & System Audio Recording → {target_hint}",
        )

    # ── Input Monitoring ────────────────────────────────────────────────────
    granted, msg = _check_macos_input_monitoring()
    if granted is True:
        report.ok(
            "macOS: Input Monitoring",
            "pyautogui accessible ✓",
            detail="Input Monitoring is for reading keystrokes; sending keystrokes uses Accessibility.",
        )
    else:
        report.warn(
            "macOS: Input Monitoring",
            f"Could not verify ({msg})",
            detail=(
                f"If Ultron needs to monitor keypresses (not just send them):\n"
                f"System Settings → Privacy & Security → Input Monitoring → {target_hint}"
            ),
        )

    # ── atomacos availability ───────────────────────────────────────────────
    if _can_import("atomacos"):
        try:
            import atomacos
            app = atomacos.getFrontmostApp()
            name = getattr(app, "AXTitle", "unknown")
            report.ok(
                "macOS: atomacos (AX API)",
                f"Working ✓  (frontmost app: '{name}')",
            )
        except Exception as e:
            report.fail(
                "macOS: atomacos (AX API)",
                f"Installed but AX call failed: {e}",
                detail="This usually means Accessibility permission is not granted.",
                fix_cmd=(
                    "open 'x-apple.systempreferences:com.apple.preference.security"
                    "?Privacy_Accessibility'"
                ),
            )
    else:
        report.warn(
            "macOS: atomacos (AX API)",
            "Not installed (optional — enables exact UI element targeting)",
            fix_cmd="pip install atomacos",
        )


def check_screenshot(report: DoctorReport):
    """Functional screenshot test."""
    try:
        import pyautogui
        from PIL import Image
        img = pyautogui.screenshot(region=(0, 0, 100, 100))

        # Check if the image is entirely black (no screen recording permission)
        if _is_mac():
            pixels = list(img.getdata())
            black_pixels = sum(1 for p in pixels if p == (0, 0, 0))
            pct_black = black_pixels / len(pixels)
            if pct_black > 0.95:
                report.fail(
                    "Screenshot test",
                    "Screenshot returned a black image — Screen Recording permission missing",
                    detail="macOS blocks screenshot access without Screen Recording permission.",
                    fix_cmd=(
                        "open 'x-apple.systempreferences:com.apple.preference.security"
                        "?Privacy_ScreenCapture'"
                    ),
                )
                return

        size = img.size
        report.ok("Screenshot test", f"Captured 100×100px region ✓  (screen size: {pyautogui.size()})")
    except ImportError:
        report.fail(
            "Screenshot test",
            "pyautogui not installed",
            fix_cmd="pip install pyautogui",
        )
    except Exception as e:
        report.fail(
            "Screenshot test",
            f"Failed: {e}",
            detail=str(e),
        )


def check_keyboard(report: DoctorReport):
    """Check that pyautogui keyboard is available (no actual keypress)."""
    try:
        import pyautogui
        # position() doesn't require Accessibility — just checks pyautogui loads
        pos = pyautogui.position()
        report.ok(
            "Keyboard/Mouse (pyautogui)",
            f"pyautogui loaded ✓  (cursor at {pos})",
            detail="Actual keyboard/mouse events require Accessibility permission.",
        )
    except ImportError:
        report.fail(
            "Keyboard/Mouse (pyautogui)",
            "pyautogui not installed",
            fix_cmd="pip install pyautogui",
        )
    except Exception as e:
        report.fail(
            "Keyboard/Mouse (pyautogui)",
            f"Failed: {e}",
        )


def check_llm_connectivity(report: DoctorReport):
    """Check LLM provider connectivity."""
    from ultron.config import UltronConfig
    provider = UltronConfig.LLM_PROVIDER

    if provider == "claude":
        key = UltronConfig.ANTHROPIC_API_KEY
        if not key or key == "your-anthropic-api-key-here":
            report.fail(
                "LLM connectivity (Claude)",
                "ANTHROPIC_API_KEY not set — cannot test connection",
            )
            return
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=key)
            # Minimal test — list models endpoint is cheap
            client.models.list()
            report.ok("LLM connectivity (Claude)", "API reachable ✓")
        except Exception as e:
            err = str(e)
            if "401" in err or "authentication" in err.lower():
                report.fail(
                    "LLM connectivity (Claude)",
                    "Authentication failed — check your API key",
                    detail=err,
                )
            elif "connection" in err.lower() or "network" in err.lower():
                report.fail(
                    "LLM connectivity (Claude)",
                    "Network error — check internet connection",
                    detail=err,
                )
            else:
                report.warn(
                    "LLM connectivity (Claude)",
                    f"Unexpected error: {err[:120]}",
                )

    elif provider == "ollama":
        try:
            import httpx
            resp = httpx.get(f"{UltronConfig.OLLAMA_HOST}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                report.ok(
                    "LLM connectivity (Ollama)",
                    f"Ollama running ✓  ({len(models)} models: {', '.join(models[:3])}{'...' if len(models)>3 else ''})",
                )
            else:
                report.warn("LLM connectivity (Ollama)", f"Ollama responded with status {resp.status_code}")
        except Exception as e:
            report.fail(
                "LLM connectivity (Ollama)",
                f"Cannot reach Ollama at {UltronConfig.OLLAMA_HOST}",
                detail=str(e),
                fix_cmd="ollama serve",
            )

    elif provider == "openai":
        key = UltronConfig.OPENAI_API_KEY
        if not key:
            report.fail("LLM connectivity (OpenAI)", "OPENAI_API_KEY not set")
        else:
            report.warn("LLM connectivity (OpenAI)", "OpenAI provider configured (connectivity test skipped)")


def check_vector_store(report: DoctorReport):
    """Try to initialise ChromaDB."""
    try:
        from ultron.vectorstore import ChromaVectorStore
        from ultron.config import UltronConfig
        store = ChromaVectorStore(persist_dir=UltronConfig.CHROMA_PERSIST_DIR)
        collections = store.client.list_collections()
        col_names = [c.name for c in collections]
        report.ok(
            "Vector store (ChromaDB)",
            f"OK ✓  ({len(col_names)} collections: {col_names or 'none yet'})",
        )
    except ImportError:
        report.fail(
            "Vector store (ChromaDB)",
            "chromadb not installed",
            fix_cmd="pip install chromadb",
        )
    except Exception as e:
        report.fail(
            "Vector store (ChromaDB)",
            f"Failed to initialise: {e}",
            detail=str(e),
        )


def check_embedder(report: DoctorReport):
    """Try to load the sentence-transformer embedder."""
    try:
        from ultron.embeddings import LocalEmbedder
        from ultron.config import UltronConfig
        embedder = LocalEmbedder(model_name=UltronConfig.EMBEDDING_MODEL)
        vecs = embedder.embed(["health check"])
        dim = len(vecs[0]) if vecs else 0
        report.ok(
            "Embedder (sentence-transformers)",
            f"Loaded '{UltronConfig.EMBEDDING_MODEL}' ✓  (dim={dim})",
        )
    except ImportError:
        report.fail(
            "Embedder",
            "sentence-transformers not installed",
            fix_cmd="pip install sentence-transformers",
        )
    except Exception as e:
        report.fail(
            "Embedder",
            f"Failed: {e}",
            detail=str(e),
        )


def check_skill_library(report: DoctorReport):
    """Check the skill library."""
    try:
        from ultron.agent.skill_library import SkillLibrary
        lib = SkillLibrary()
        skills = lib.list_skills()
        if skills:
            names = ", ".join(s.name for s in skills[:5])
            extra = f" + {len(skills)-5} more" if len(skills) > 5 else ""
            report.ok(
                "Skill library",
                f"{len(skills)} skill(s) loaded ✓  [{names}{extra}]",
            )
        else:
            report.warn(
                "Skill library",
                "No skills yet — run bootstrap_skills.py to pre-load dev skills",
                fix_cmd="python bootstrap_skills.py",
            )
    except Exception as e:
        report.fail(
            "Skill library",
            f"Failed to load: {e}",
            detail=str(e),
        )


def check_tesseract(report: DoctorReport):
    """Check if Tesseract OCR binary is installed."""
    try:
        result = subprocess.run(
            ["tesseract", "--version"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            ver_line = result.stdout.splitlines()[0] if result.stdout else "unknown version"
            report.ok("Tesseract OCR", f"{ver_line} ✓")
        else:
            report.warn(
                "Tesseract OCR",
                "tesseract binary not found — OCR will be unavailable",
                fix_cmd="brew install tesseract",
            )
    except FileNotFoundError:
        report.warn(
            "Tesseract OCR",
            "tesseract not on PATH — OCR disabled",
            fix_cmd="brew install tesseract  # macOS\n  sudo apt install tesseract-ocr  # Linux",
        )
    except Exception as e:
        report.warn("Tesseract OCR", f"Could not verify: {e}")


def check_git(report: DoctorReport):
    """Verify git is available (needed for git-related skills)."""
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            report.ok("git", result.stdout.strip())
        else:
            report.warn("git", "git returned non-zero exit")
    except FileNotFoundError:
        report.warn("git", "git not on PATH", fix_cmd="brew install git")
    except Exception as e:
        report.warn("git", f"Could not verify: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_doctor(verbose: bool = False, fix: bool = False) -> DoctorReport:
    """Run all health checks and print a rich report.

    Args:
        verbose: Show detail strings for every check.
        fix:     Attempt to auto-open fix URLs / run fix commands.

    Returns:
        DoctorReport with all results.
    """
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich import box

    console = Console()
    report  = DoctorReport()

    console.print(Panel.fit(
        "[bold cyan]Ultron Doctor[/bold cyan] — System Health Check",
        border_style="cyan",
    ))
    console.print()

    # ── Run all checks ─────────────────────────────────────────────────────
    with console.status("[cyan]Running checks…[/cyan]"):
        check_python(report)
        check_platform(report)
        check_packages(report)
        check_config(report)
        check_app_bundle(report)           # must run before check_macos_permissions
        check_macos_permissions(report)    # no-op on non-macOS
        check_screenshot(report)
        check_keyboard(report)
        check_tesseract(report)
        check_git(report)
        check_llm_connectivity(report)
        check_vector_store(report)
        check_embedder(report)
        check_skill_library(report)

    # ── Render table ───────────────────────────────────────────────────────
    STATUS_ICON = {
        Status.OK:   "[green]  ✓[/green]",
        Status.WARN: "[yellow]  ⚠[/yellow]",
        Status.FAIL: "[red]  ✗[/red]",
        Status.SKIP: "[dim]  –[/dim]",
    }

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold")
    table.add_column("", width=4, no_wrap=True)
    table.add_column("Check",   style="bold", min_width=38)
    table.add_column("Result",  min_width=50)

    if verbose:
        table.add_column("Detail", style="dim", min_width=40)

    for c in report.checks:
        icon  = STATUS_ICON[c.status]
        color = {
            Status.OK:   "green",
            Status.WARN: "yellow",
            Status.FAIL: "red",
            Status.SKIP: "dim",
        }[c.status]
        msg = f"[{color}]{c.message}[/{color}]"
        if verbose:
            table.add_row(icon, c.name, msg, c.detail or "")
        else:
            table.add_row(icon, c.name, msg)

    console.print(table)
    console.print()

    # ── Summary ────────────────────────────────────────────────────────────
    n_ok   = report.n_ok
    n_warn = report.n_warn
    n_fail = report.n_fail

    summary = (
        f"[green]{n_ok} passed[/green]"
        + (f"  [yellow]{n_warn} warnings[/yellow]" if n_warn else "")
        + (f"  [red]{n_fail} failed[/red]"         if n_fail else "")
    )
    console.print(f"  Summary: {summary}\n")

    # ── Fix suggestions ────────────────────────────────────────────────────
    problems = [c for c in report.checks if c.status in (Status.FAIL, Status.WARN) and c.fix_cmd]
    if problems:
        console.print("[bold]Fix suggestions:[/bold]")
        for c in problems:
            label = "[red]✗[/red]" if c.status == Status.FAIL else "[yellow]⚠[/yellow]"
            console.print(f"  {label} [bold]{c.name}[/bold]")
            for line in c.fix_cmd.splitlines():
                console.print(f"      [cyan]{line}[/cyan]")

            if fix and c.fix_cmd:
                _try_autofix(c, console)
        console.print()

    # ── Final verdict ──────────────────────────────────────────────────────
    if report.passed and n_warn == 0:
        console.print(Panel.fit(
            "[bold green]✓ All checks passed — Ultron is ready![/bold green]",
            border_style="green",
        ))
    elif report.passed:
        console.print(Panel.fit(
            f"[bold yellow]⚠ {n_warn} warning(s) — Ultron will work, but some features may be limited.[/bold yellow]",
            border_style="yellow",
        ))
    else:
        console.print(Panel.fit(
            f"[bold red]✗ {n_fail} check(s) failed — fix the issues above before running Ultron.[/bold red]",
            border_style="red",
        ))

    return report


def _try_autofix(check: CheckResult, console):
    """Attempt to auto-open the fix for a failed/warning check."""
    cmd = check.fix_cmd.splitlines()[0]  # first line only
    if cmd.startswith("open "):
        try:
            subprocess.Popen(cmd, shell=True)
            console.print(f"      [dim]→ opened fix panel[/dim]")
        except Exception:
            pass
    # pip installs and brew commands are too risky to auto-run


if __name__ == "__main__":
    import sys
    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    fix     = "--fix"     in sys.argv
    report  = run_doctor(verbose=verbose, fix=fix)
    sys.exit(0 if report.passed else 1)
