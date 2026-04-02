#!/usr/bin/env python3
"""
bootstrap_skills.py — Pre-loads Ultron's skill library with common dev environment tasks.

Run from the project root:
    python bootstrap_skills.py

This script directly creates SkillDefinition objects and saves them to the
skill library (ultron_data/skills.json + ChromaDB vector store).

No LLM calls needed — these are hand-crafted, immediately ready for replay.
After running, try:
    ultron agent run "open terminal"
    ultron agent run "run tests"
    ultron agent run "commit my changes with message 'fix: update config'"
    ultron agent run "open ultron in vs code"
    ultron agent skills list
"""

import sys
import uuid
import logging
from pathlib import Path

# Ensure the package is importable from the project root
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.WARNING)  # suppress noisy logs during bootstrap

from ultron.agent.skill_library import SkillLibrary
from ultron.models import SkillDefinition, ActionStep


# ──────────────────────────────────────────────────────────────────────────────
# PRE-FLIGHT PERMISSION CHECK
# ──────────────────────────────────────────────────────────────────────────────

def check_permissions() -> bool:
    """Verify required macOS permissions before teaching any skills.

    Desktop automation skills need:
      - Accessibility  → keyboard/mouse control, atomacos AX API
      - Screen Recording → screenshots (used for checkpoint verification)

    Returns True if all critical permissions are available, False otherwise.
    Prints actionable guidance when permissions are missing.
    """
    import platform, subprocess, ctypes

    if platform.system() != "Darwin":
        # Linux/Windows: pyautogui generally works without extra permission grants
        print("ℹ  Non-macOS system — skipping macOS permission checks.")
        return True

    all_ok = True

    # ── Accessibility ──────────────────────────────────────────────────────────
    print("  Checking macOS Accessibility permission...", end=" ", flush=True)
    try:
        result = subprocess.run(
            ["osascript", "-e",
             'tell application "System Events" to get name of first process'],
            capture_output=True, text=True, timeout=5,
        )
        stderr = (result.stderr or "").lower()
        if result.returncode == 0:
            print("✓  Granted")
        elif "not allowed" in stderr or "assistive" in stderr or "1743" in stderr:
            print("✗  NOT GRANTED")
            print()
            print("  ⛔  Accessibility permission is required for keyboard and mouse control.")
            print("      Fix: System Settings → Privacy & Security → Accessibility")
            print("           → add Terminal (or iTerm2, VS Code) to the allowed list.")
            print()
            print("      Quick-open: open 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility'")
            print()
            all_ok = False
        else:
            print(f"?  Could not determine (exit {result.returncode})")
    except Exception as e:
        print(f"?  Error: {e}")

    # ── Screen Recording ───────────────────────────────────────────────────────
    print("  Checking macOS Screen Recording permission...", end=" ", flush=True)
    try:
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        granted: bool = cg.CGPreflightScreenCaptureAccess()
        if granted:
            print("✓  Granted")
        else:
            print("✗  NOT GRANTED")
            print()
            print("  ⛔  Screen Recording permission is required for checkpoint screenshots.")
            print("      Fix: System Settings → Privacy & Security → Screen & System Audio Recording")
            print("           → add Terminal (or iTerm2, VS Code) to the allowed list.")
            print()
            print("      Quick-open: open 'x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture'")
            print()
            all_ok = False
    except Exception:
        # Fallback: take a tiny screenshot and check for black pixels
        try:
            import pyautogui
            img = pyautogui.screenshot(region=(0, 0, 20, 20))
            pixels = list(img.getdata())
            if all(p == (0, 0, 0) for p in pixels):
                print("✗  NOT GRANTED (screenshot returned black pixels)")
                print()
                print("  ⛔  Screen Recording permission missing — screenshots will be black.")
                print("      Fix: System Settings → Privacy & Security → Screen & System Audio Recording")
                print()
                all_ok = False
            else:
                print("✓  Granted (inferred from screenshot pixels)")
        except Exception as e2:
            print(f"?  Could not determine: {e2}")

    # ── pyautogui importable ───────────────────────────────────────────────────
    print("  Checking pyautogui...", end=" ", flush=True)
    try:
        import pyautogui
        pyautogui.position()  # safe — just reads cursor coords
        print("✓  OK")
    except ImportError:
        print("✗  NOT INSTALLED")
        print("      Fix: pip install pyautogui")
        all_ok = False
    except Exception as e:
        print(f"⚠  Loaded but error: {e}")

    return all_ok

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def step(tool: str, action: str, description: str, wait_ms: int = 300, checkpoint: bool = False, **params) -> ActionStep:
    """Shorthand for creating an ActionStep."""
    return ActionStep(
        tool=tool,
        action=action,
        params=params,
        wait_after_ms=wait_ms,
        checkpoint=checkpoint,
        description=description,
    )

def skill(name: str, description: str, steps: list, domain: str = "system", tags: list = None, parameters: list = None) -> SkillDefinition:
    """Shorthand for creating a SkillDefinition."""
    return SkillDefinition(
        skill_id=str(uuid.uuid4()),
        name=name,
        description=description,
        steps=steps,
        domain=domain,
        tags=tags or [],
        parameters=parameters or [],
    )


# ──────────────────────────────────────────────────────────────────────────────
# SKILL DEFINITIONS
# ──────────────────────────────────────────────────────────────────────────────
# macOS-centric (Spotlight = Cmd+Space). Adjust hotkeys for Linux/Windows.
#
# Keyboard actions:
#   tool="keyboard", action="hotkey",    keys=[...]      → press key combo
#   tool="keyboard", action="type_text", text="..."      → type a string
#   tool="keyboard", action="press_key", key="..."       → press single key
#
# Screen actions:
#   tool="screen",   action="screenshot"                 → capture screen
#
# Wait (no-op pause):
#   tool="wait",     action="sleep",     seconds=N       → pause N seconds
# ──────────────────────────────────────────────────────────────────────────────

SKILLS = [

    # ── 1. OPEN TERMINAL ──────────────────────────────────────────────────────
    skill(
        name="open_terminal",
        description="Open a new terminal window",
        tags=["terminal", "shell", "dev"],
        steps=[
            step("keyboard", "hotkey",    "Open Spotlight search",  wait_ms=400, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Terminal'",        wait_ms=600, text="Terminal"),
            step("keyboard", "press_key", "Launch Terminal",        wait_ms=1000, checkpoint=True, key="return"),
        ],
    ),

    # ── 2. RUN PYTEST ─────────────────────────────────────────────────────────
    skill(
        name="run_tests",
        description="Run the test suite with pytest in the current project",
        tags=["testing", "pytest", "dev"],
        steps=[
            # Bring terminal to front (assumes it's open or in Dock)
            step("keyboard", "hotkey",    "Bring terminal to focus",     wait_ms=300, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Terminal'",             wait_ms=500, text="Terminal"),
            step("keyboard", "press_key", "Open terminal",               wait_ms=800, key="return"),
            # Run pytest
            step("keyboard", "type_text", "Type pytest command",         wait_ms=200, text="pytest -v"),
            step("keyboard", "press_key", "Execute pytest",              wait_ms=3000, checkpoint=True, key="return"),
        ],
    ),

    # ── 3. OPEN PROJECT IN VS CODE (parameterized) ───────────────────────────
    skill(
        name="open_project_vscode",
        description="Open {project_path} in VS Code",
        tags=["vscode", "editor", "dev"],
        parameters=["project_path"],
        steps=[
            step("keyboard", "hotkey",    "Open Spotlight",              wait_ms=400, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Terminal'",             wait_ms=500, text="Terminal"),
            step("keyboard", "press_key", "Open terminal",               wait_ms=800, key="return"),
            step("keyboard", "type_text", "Type code command",           wait_ms=200, text="code {project_path}"),
            step("keyboard", "press_key", "Execute code command",        wait_ms=1500, checkpoint=True, key="return"),
        ],
    ),

    # ── 4. GIT STATUS ─────────────────────────────────────────────────────────
    skill(
        name="git_status",
        description="Show git status in the terminal",
        tags=["git", "version-control", "dev"],
        steps=[
            step("keyboard", "hotkey",    "Bring terminal to focus",     wait_ms=300, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Terminal'",             wait_ms=500, text="Terminal"),
            step("keyboard", "press_key", "Open terminal",               wait_ms=800, key="return"),
            step("keyboard", "type_text", "Type git status",             wait_ms=200, text="git status"),
            step("keyboard", "press_key", "Execute git status",          wait_ms=500, checkpoint=True, key="return"),
        ],
    ),

    # ── 5. GIT COMMIT AND PUSH (parameterized) ───────────────────────────────
    skill(
        name="git_commit_push",
        description="Stage all changes, commit with message {message}, and push to origin",
        tags=["git", "commit", "push", "version-control"],
        parameters=["message"],
        steps=[
            step("keyboard", "hotkey",    "Bring terminal to focus",     wait_ms=300, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Terminal'",             wait_ms=500, text="Terminal"),
            step("keyboard", "press_key", "Open terminal",               wait_ms=800, key="return"),
            step("keyboard", "type_text", "Stage all changes",           wait_ms=200, text="git add -A"),
            step("keyboard", "press_key", "Execute git add",             wait_ms=400, key="return"),
            step("keyboard", "type_text", "Commit with message",         wait_ms=200, text='git commit -m "{message}"'),
            step("keyboard", "press_key", "Execute git commit",          wait_ms=600, checkpoint=True, key="return"),
            step("keyboard", "type_text", "Push to origin",              wait_ms=200, text="git push"),
            step("keyboard", "press_key", "Execute git push",            wait_ms=2000, checkpoint=True, key="return"),
        ],
    ),

    # ── 6. OPEN LOCALHOST IN BROWSER ─────────────────────────────────────────
    skill(
        name="open_localhost",
        description="Open localhost {port} in the default browser",
        tags=["browser", "localhost", "dev", "server"],
        parameters=["port"],
        steps=[
            step("keyboard", "hotkey",    "Open Spotlight",              wait_ms=400, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Chrome' or browser",    wait_ms=500, text="Google Chrome"),
            step("keyboard", "press_key", "Open browser",                wait_ms=1000, key="return"),
            # Cmd+L focuses the address bar in Chrome/Safari/Firefox
            step("keyboard", "hotkey",    "Focus address bar",           wait_ms=300, keys=["command", "l"]),
            step("keyboard", "type_text", "Type localhost URL",          wait_ms=200, text="http://localhost:{port}"),
            step("keyboard", "press_key", "Navigate to localhost",       wait_ms=1000, checkpoint=True, key="return"),
        ],
    ),

    # ── 7. ACTIVATE PYTHON VENV ──────────────────────────────────────────────
    skill(
        name="activate_venv",
        description="Activate the Python virtual environment in the current project",
        tags=["python", "venv", "dev"],
        steps=[
            step("keyboard", "hotkey",    "Bring terminal to focus",     wait_ms=300, keys=["command", "space"]),
            step("keyboard", "type_text", "Type 'Terminal'",             wait_ms=500, text="Terminal"),
            step("keyboard", "press_key", "Open terminal",               wait_ms=800, key="return"),
            step("keyboard", "type_text", "Activate venv",               wait_ms=200, text="source .venv/bin/activate || source venv/bin/activate"),
            step("keyboard", "press_key", "Execute activation",          wait_ms=600, checkpoint=True, key="return"),
        ],
    ),

    # ── 8. TAKE SCREENSHOT ───────────────────────────────────────────────────
    skill(
        name="take_screenshot",
        description="Take a screenshot of the current screen",
        tags=["screenshot", "screen", "utility"],
        domain="utility",
        steps=[
            step("screen", "screenshot", "Capture current screen", wait_ms=100, checkpoint=False),
        ],
    ),

    # ── 9. SWITCH TO LAST APP ────────────────────────────────────────────────
    skill(
        name="switch_app",
        description="Switch to the last used application",
        tags=["switch", "app", "navigation"],
        domain="system",
        steps=[
            step("keyboard", "hotkey", "Switch to previous app", wait_ms=300, keys=["command", "tab"]),
        ],
    ),

    # ── 10. CLEAR TERMINAL ───────────────────────────────────────────────────
    skill(
        name="clear_terminal",
        description="Clear the terminal screen",
        tags=["terminal", "clear", "dev"],
        steps=[
            step("keyboard", "type_text", "Type clear command", wait_ms=200, text="clear"),
            step("keyboard", "press_key", "Execute clear",       wait_ms=300, key="return"),
        ],
    ),

]


# ──────────────────────────────────────────────────────────────────────────────
# BOOTSTRAP RUNNER
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("\n🤖 Ultron Skill Bootstrap")
    print("=" * 50)

    # ── Permission pre-flight ──────────────────────────────────────────────────
    print("\n📋 Pre-flight permission check:")
    perms_ok = check_permissions()
    if not perms_ok:
        print("⚠️  One or more permissions are missing.")
        print("   Skills will be saved to disk, but WILL FAIL at runtime until permissions are granted.")
        answer = input("\n   Continue anyway? [y/N] ").strip().lower()
        if answer != "y":
            print("Aborted. Fix permissions first, then re-run.")
            sys.exit(1)
    else:
        print("\n   All permissions OK ✓\n")

    # ── Load skill library ─────────────────────────────────────────────────────
    try:
        library = SkillLibrary()
    except Exception as e:
        print(f"❌ Failed to initialize SkillLibrary: {e}")
        print("   Make sure you're running from the project root and dependencies are installed.")
        sys.exit(1)

    existing = {s.name for s in library.list_skills()}
    added, skipped = [], []

    for s in SKILLS:
        if s.name in existing:
            skipped.append(s.name)
            continue
        try:
            library.save_skill(s)
            added.append(s.name)
            print(f"  ✅  {s.name:30s}  —  {s.description}")
        except Exception as e:
            print(f"  ❌  {s.name:30s}  —  ERROR: {e}")

    print()
    if added:
        print(f"✨ Added {len(added)} skill(s).")
    if skipped:
        print(f"⏭️  Skipped {len(skipped)} already-existing skill(s): {', '.join(skipped)}")

    total = len(library.list_skills())
    print(f"\n📚 Skill library now has {total} skill(s) total.")
    print("\nTry them:")
    print("  ultron agent run 'open terminal'")
    print("  ultron agent run 'run tests'")
    print("  ultron agent run 'commit my changes with message fix: update config'")
    print("  ultron agent run 'open ultron in vs code'")
    print("  ultron agent skills list")
    print()


if __name__ == "__main__":
    main()
