#!/usr/bin/env python3
"""
bootstrap_skills.py — Pre-loads Ultron's skill library with common dev environment tasks.

Automatically detects the OS (macOS / Windows / Linux) and registers the
correct hotkeys and shell commands for that platform.

Run from the project root:
    python bootstrap_skills.py

After running, try:
    ultron agent run "open terminal"
    ultron agent run "run tests"
    ultron agent run "commit my changes with message 'fix: update config'"
    ultron agent run "open project in vs code"
    ultron agent skills list

Key differences per OS
──────────────────────
  macOS   — Spotlight (Cmd+Space), Cmd+Tab, source activate, clear
  Windows — Start/Run (Win+R), Alt+Tab, .\\activate, cls
  Linux   — Super key or Ctrl+Alt+T, Alt+Tab, source activate, clear
"""

import platform
import sys
import uuid
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.WARNING)

from ultron.agent.skill_library import SkillLibrary
from ultron.models import SkillDefinition, ActionStep

OS = platform.system()   # "Darwin" | "Windows" | "Linux"


# ──────────────────────────────────────────────────────────────────────────────
# PRE-FLIGHT PERMISSION CHECK
# ──────────────────────────────────────────────────────────────────────────────

def check_permissions() -> bool:
    """
    Verify OS-level permissions/prerequisites before teaching skills.

    macOS  — checks Accessibility and Screen Recording via system APIs.
    Windows — checks pyautogui works (no special grants needed).
    Linux  — checks pyautogui works and DISPLAY is set (for X11).
    """
    import subprocess, ctypes

    print(f"  Detected OS: {OS}")

    # ── macOS ──────────────────────────────────────────────────────────────────
    if OS == "Darwin":
        all_ok = True

        # Accessibility
        print("  Checking Accessibility permission...", end=" ", flush=True)
        try:
            r = subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to get name of first process'],
                capture_output=True, text=True, timeout=5,
            )
            stderr = (r.stderr or "").lower()
            if r.returncode == 0:
                print("✓  Granted")
            elif "not allowed" in stderr or "assistive" in stderr or "1743" in stderr:
                print("✗  NOT GRANTED")
                print("  ⛔  Fix: System Settings → Privacy & Security → Accessibility")
                print("         → add Terminal / iTerm2 / VS Code to the list.")
                print("  Permanent fix: python create_app_bundle.py --install")
                print()
                all_ok = False
            else:
                print(f"?  Could not determine (exit {r.returncode})")
        except Exception as e:
            print(f"?  Error: {e}")

        # Screen Recording
        print("  Checking Screen Recording permission...", end=" ", flush=True)
        try:
            cg = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
            )
            cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
            if cg.CGPreflightScreenCaptureAccess():
                print("✓  Granted")
            else:
                print("✗  NOT GRANTED")
                print("  ⛔  Fix: System Settings → Privacy & Security → Screen & System Audio Recording")
                print("         → add Terminal / iTerm2 / VS Code to the list.")
                print("  Permanent fix: python create_app_bundle.py --install")
                print()
                all_ok = False
        except Exception:
            # Fallback: pixel check
            try:
                import pyautogui
                img = pyautogui.screenshot(region=(0, 0, 20, 20))
                if all(p == (0, 0, 0) for p in img.getdata()):
                    print("✗  NOT GRANTED (screenshot is black)")
                    all_ok = False
                else:
                    print("✓  Granted (inferred)")
            except Exception as e2:
                print(f"?  Could not determine: {e2}")

        # pyautogui
        print("  Checking pyautogui...", end=" ", flush=True)
        try:
            import pyautogui; pyautogui.position(); print("✓  OK")
        except ImportError:
            print("✗  NOT INSTALLED — run: pip install pyautogui"); all_ok = False
        except Exception as e:
            print(f"⚠  {e}")

        return all_ok

    # ── Windows ────────────────────────────────────────────────────────────────
    elif OS == "Windows":
        all_ok = True

        print("  Checking pyautogui...", end=" ", flush=True)
        try:
            import pyautogui; pyautogui.position(); print("✓  OK")
        except ImportError:
            print("✗  NOT INSTALLED — run: pip install pyautogui"); all_ok = False
        except Exception as e:
            print(f"⚠  {e}")

        # On Windows, UAC can prevent sending input to elevated windows.
        # Warn if NOT running as administrator.
        print("  Checking administrator privileges...", end=" ", flush=True)
        try:
            import ctypes as _ct
            is_admin = bool(_ct.windll.shell32.IsUserAnAdmin())
            if is_admin:
                print("✓  Running as Administrator")
            else:
                print("⚠  Not Administrator")
                print("     Some tasks (controlling UAC dialogs, elevated windows)")
                print("     may fail. Re-run as Administrator if you hit issues.")
        except Exception as e:
            print(f"?  Could not determine: {e}")

        # Check Windows Defender / script execution policy for PowerShell
        print("  Checking PowerShell execution policy...", end=" ", flush=True)
        try:
            r = subprocess.run(
                ["powershell", "-Command", "Get-ExecutionPolicy"],
                capture_output=True, text=True, timeout=5,
            )
            policy = r.stdout.strip()
            if policy in ("Restricted",):
                print(f"⚠  {policy} — venv activation scripts may be blocked")
                print("     Fix: powershell Set-ExecutionPolicy -Scope CurrentUser RemoteSigned")
            else:
                print(f"✓  {policy}")
        except FileNotFoundError:
            print("?  PowerShell not on PATH")
        except Exception as e:
            print(f"?  {e}")

        return all_ok

    # ── Linux ──────────────────────────────────────────────────────────────────
    else:
        all_ok = True

        # DISPLAY env var (X11 / XWayland required for pyautogui)
        print("  Checking display server...", end=" ", flush=True)
        display = platform.os.environ.get("DISPLAY", "") if hasattr(platform, "os") else \
                  __import__("os").environ.get("DISPLAY", "")
        wayland = __import__("os").environ.get("WAYLAND_DISPLAY", "")
        if display:
            print(f"✓  X11 DISPLAY={display}")
        elif wayland:
            print(f"⚠  Wayland detected (WAYLAND_DISPLAY={wayland})")
            print("     pyautogui needs XWayland. Ensure XWayland is running.")
            print("     Or set: GDK_BACKEND=x11 before launching Ultron.")
        else:
            print("✗  No DISPLAY or WAYLAND_DISPLAY — GUI automation will fail")
            print("     Are you running in a headless environment?")
            all_ok = False

        print("  Checking pyautogui...", end=" ", flush=True)
        try:
            import pyautogui; pyautogui.position(); print("✓  OK")
        except ImportError:
            print("✗  NOT INSTALLED — run: pip install pyautogui"); all_ok = False
        except Exception as e:
            print(f"⚠  {e} (is a display server running?)")
            all_ok = False

        # Check desktop environment (affects which launcher hotkey to use)
        print("  Detecting desktop environment...", end=" ", flush=True)
        de = __import__("os").environ.get("XDG_CURRENT_DESKTOP", "") or \
             __import__("os").environ.get("DESKTOP_SESSION", "unknown")
        print(f"  {de or 'unknown'}")
        if not de:
            print("     ⚠  Could not detect DE — skills will use GNOME-style hotkeys (Super key).")
            print("        Re-run with --de=kde / --de=xfce / --de=gnome if needed.")

        return all_ok


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def step(tool: str, action: str, description: str,
         wait_ms: int = 300, checkpoint: bool = False, **params) -> ActionStep:
    return ActionStep(
        tool=tool, action=action, params=params,
        wait_after_ms=wait_ms, checkpoint=checkpoint, description=description,
    )

def skill(name: str, description: str, steps: list,
          domain: str = "system", tags: list = None,
          parameters: list = None) -> SkillDefinition:
    return SkillDefinition(
        skill_id=str(uuid.uuid4()),
        name=name, description=description,
        steps=steps, domain=domain,
        tags=tags or [], parameters=parameters or [],
    )


# ──────────────────────────────────────────────────────────────────────────────
# CROSS-PLATFORM SKILL BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def build_skills(os_name: str) -> list[SkillDefinition]:
    """Return the skill list appropriate for the given OS."""

    # ── OS flags ──────────────────────────────────────────────────────────────
    is_mac     = os_name == "Darwin"
    is_windows = os_name == "Windows"
    is_linux   = os_name == "Linux"

    # ── Platform-specific constants ───────────────────────────────────────────

    if is_mac:
        # Spotlight launcher
        LAUNCHER_HOTKEY   = ["command", "space"]
        LAUNCHER_WAIT     = 400
        # App switcher
        APP_SWITCH_HOTKEY = ["command", "tab"]
        # Browser address bar
        ADDRESS_BAR_HOTKEY = ["command", "l"]
        # Terminal app name (typed into Spotlight)
        TERMINAL_APP      = "Terminal"
        TERMINAL_WAIT     = 600
        # venv activate command
        VENV_ACTIVATE     = "source .venv/bin/activate || source venv/bin/activate"
        # Clear screen command
        CLEAR_CMD         = "clear"
        # Enter key name
        ENTER_KEY         = "return"

    elif is_windows:
        # Win+R opens the Run dialog — most reliable across all Windows versions
        LAUNCHER_HOTKEY   = ["win", "r"]
        LAUNCHER_WAIT     = 400
        APP_SWITCH_HOTKEY = ["alt", "tab"]
        ADDRESS_BAR_HOTKEY = ["ctrl", "l"]
        # In the Run dialog we type "powershell" directly
        TERMINAL_APP      = "powershell"
        TERMINAL_WAIT     = 400
        # Windows venv activation
        VENV_ACTIVATE     = ".venv\\Scripts\\activate 2>nul || venv\\Scripts\\activate"
        CLEAR_CMD         = "cls"
        ENTER_KEY         = "enter"

    else:  # Linux
        # Super key opens GNOME Activities / KDE launcher
        # Ctrl+Alt+T is a common terminal shortcut on Ubuntu/GNOME
        LAUNCHER_HOTKEY   = ["super"]
        LAUNCHER_WAIT     = 500
        APP_SWITCH_HOTKEY = ["alt", "tab"]
        ADDRESS_BAR_HOTKEY = ["ctrl", "l"]
        TERMINAL_APP      = "terminal"
        TERMINAL_WAIT     = 600
        VENV_ACTIVATE     = "source .venv/bin/activate || source venv/bin/activate"
        CLEAR_CMD         = "clear"
        ENTER_KEY         = "return"

    # ── Helper: open a terminal window ────────────────────────────────────────
    # Reused as the first few steps of many skills.
    def open_terminal_steps(label: str = "") -> list:
        prefix = f"[{label}] " if label else ""
        if is_windows:
            # Win+R → "powershell" → Enter
            return [
                step("keyboard", "hotkey",    f"{prefix}Open Run dialog",   wait_ms=LAUNCHER_WAIT,  keys=LAUNCHER_HOTKEY),
                step("keyboard", "type_text", f"{prefix}Type powershell",   wait_ms=300,            text=TERMINAL_APP),
                step("keyboard", "press_key", f"{prefix}Open terminal",     wait_ms=1200,           key=ENTER_KEY),
            ]
        else:
            # macOS: Spotlight → Terminal; Linux: Super → "terminal"
            return [
                step("keyboard", "hotkey",    f"{prefix}Open launcher",     wait_ms=LAUNCHER_WAIT,  keys=LAUNCHER_HOTKEY),
                step("keyboard", "type_text", f"{prefix}Type terminal",     wait_ms=TERMINAL_WAIT,  text=TERMINAL_APP),
                step("keyboard", "press_key", f"{prefix}Launch terminal",   wait_ms=1000,           key=ENTER_KEY),
            ]

    # ── Helper: open a browser window ─────────────────────────────────────────
    def open_browser_steps() -> list:
        if is_windows:
            return [
                step("keyboard", "hotkey",    "Open Run dialog",    wait_ms=LAUNCHER_WAIT, keys=["win", "r"]),
                step("keyboard", "type_text", "Type chrome",        wait_ms=300,           text="chrome"),
                step("keyboard", "press_key", "Open browser",       wait_ms=1500,          key=ENTER_KEY),
            ]
        elif is_linux:
            return [
                step("keyboard", "hotkey",    "Open launcher",      wait_ms=LAUNCHER_WAIT, keys=LAUNCHER_HOTKEY),
                step("keyboard", "type_text", "Type browser name",  wait_ms=TERMINAL_WAIT, text="google-chrome"),
                step("keyboard", "press_key", "Launch browser",     wait_ms=1500,          key=ENTER_KEY),
            ]
        else:  # macOS
            return [
                step("keyboard", "hotkey",    "Open Spotlight",     wait_ms=LAUNCHER_WAIT,  keys=LAUNCHER_HOTKEY),
                step("keyboard", "type_text", "Type Chrome",        wait_ms=TERMINAL_WAIT,  text="Google Chrome"),
                step("keyboard", "press_key", "Launch browser",     wait_ms=1500,           key=ENTER_KEY),
            ]

    # ─────────────────────────────────────────────────────────────────────────
    # SKILL DEFINITIONS
    # All skills below are built from the OS-specific constants above.
    # ─────────────────────────────────────────────────────────────────────────

    skills = []

    # ── 1. OPEN TERMINAL ──────────────────────────────────────────────────────
    skills.append(skill(
        name="open_terminal",
        description="Open a new terminal window",
        tags=["terminal", "shell", "dev"],
        steps=open_terminal_steps(),
    ))

    # ── 2. RUN PYTEST ─────────────────────────────────────────────────────────
    skills.append(skill(
        name="run_tests",
        description="Run the test suite with pytest in the current project",
        tags=["testing", "pytest", "dev"],
        steps=[
            *open_terminal_steps("run_tests"),
            step("keyboard", "type_text", "Type pytest command", wait_ms=200, text="pytest -v"),
            step("keyboard", "press_key", "Execute pytest",      wait_ms=3000, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 3. OPEN PROJECT IN VS CODE (parameterized) ───────────────────────────
    skills.append(skill(
        name="open_project_vscode",
        description="Open {project_path} in VS Code",
        tags=["vscode", "editor", "dev"],
        parameters=["project_path"],
        steps=[
            *open_terminal_steps("vscode"),
            step("keyboard", "type_text", "Type code command",   wait_ms=200,  text="code {project_path}"),
            step("keyboard", "press_key", "Execute code command", wait_ms=1500, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 4. GIT STATUS ─────────────────────────────────────────────────────────
    skills.append(skill(
        name="git_status",
        description="Show git status in the terminal",
        tags=["git", "version-control", "dev"],
        steps=[
            *open_terminal_steps("git_status"),
            step("keyboard", "type_text", "Type git status", wait_ms=200, text="git status"),
            step("keyboard", "press_key", "Execute",          wait_ms=500, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 5. GIT COMMIT AND PUSH (parameterized) ───────────────────────────────
    skills.append(skill(
        name="git_commit_push",
        description="Stage all changes, commit with message {message}, and push to origin",
        tags=["git", "commit", "push", "version-control"],
        parameters=["message"],
        steps=[
            *open_terminal_steps("git"),
            step("keyboard", "type_text", "Stage all",        wait_ms=200, text="git add -A"),
            step("keyboard", "press_key", "Execute git add",  wait_ms=400, key=ENTER_KEY),
            step("keyboard", "type_text", "Commit",           wait_ms=200, text='git commit -m "{message}"'),
            step("keyboard", "press_key", "Execute commit",   wait_ms=600, checkpoint=True, key=ENTER_KEY),
            step("keyboard", "type_text", "Push",             wait_ms=200, text="git push"),
            step("keyboard", "press_key", "Execute push",     wait_ms=2000, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 6. OPEN LOCALHOST IN BROWSER (parameterized) ─────────────────────────
    skills.append(skill(
        name="open_localhost",
        description="Open localhost {port} in the browser",
        tags=["browser", "localhost", "dev", "server"],
        parameters=["port"],
        steps=[
            *open_browser_steps(),
            step("keyboard", "hotkey",    "Focus address bar",   wait_ms=300,  keys=ADDRESS_BAR_HOTKEY),
            step("keyboard", "type_text", "Type localhost URL",  wait_ms=200,  text="http://localhost:{port}"),
            step("keyboard", "press_key", "Navigate",            wait_ms=1000, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 7. ACTIVATE PYTHON VENV ──────────────────────────────────────────────
    skills.append(skill(
        name="activate_venv",
        description="Activate the Python virtual environment in the current project",
        tags=["python", "venv", "dev"],
        steps=[
            *open_terminal_steps("venv"),
            step("keyboard", "type_text", "Activate venv",    wait_ms=200, text=VENV_ACTIVATE),
            step("keyboard", "press_key", "Execute activate", wait_ms=600, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 8. INSTALL DEPENDENCIES ───────────────────────────────────────────────
    skills.append(skill(
        name="install_dependencies",
        description="Install project dependencies from requirements.txt",
        tags=["python", "pip", "dev", "dependencies"],
        steps=[
            *open_terminal_steps("pip"),
            step("keyboard", "type_text", "Run pip install", wait_ms=200,  text="pip install -r requirements.txt"),
            step("keyboard", "press_key", "Execute",         wait_ms=5000, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 9. TAKE SCREENSHOT ───────────────────────────────────────────────────
    # Cross-platform — pyautogui works on all OSes.
    skills.append(skill(
        name="take_screenshot",
        description="Take a screenshot of the current screen",
        tags=["screenshot", "screen", "utility"],
        domain="utility",
        steps=[
            step("screen", "screenshot", "Capture current screen", wait_ms=100),
        ],
    ))

    # ── 10. SWITCH TO LAST APP ────────────────────────────────────────────────
    skills.append(skill(
        name="switch_app",
        description="Switch to the last used application",
        tags=["switch", "app", "navigation"],
        steps=[
            step("keyboard", "hotkey", "Switch to previous app", wait_ms=300, keys=APP_SWITCH_HOTKEY),
        ],
    ))

    # ── 11. CLEAR TERMINAL ───────────────────────────────────────────────────
    # cls on Windows, clear on macOS/Linux.
    skills.append(skill(
        name="clear_terminal",
        description="Clear the terminal screen",
        tags=["terminal", "clear", "dev"],
        steps=[
            step("keyboard", "type_text", "Type clear command", wait_ms=200, text=CLEAR_CMD),
            step("keyboard", "press_key", "Execute",            wait_ms=300, key=ENTER_KEY),
        ],
    ))

    # ── 12. COPY TO CLIPBOARD ─────────────────────────────────────────────────
    # Uses the OS-appropriate Select All + Copy shortcut.
    if is_mac:
        copy_keys  = ["command", "c"]
        selall_keys = ["command", "a"]
    else:
        copy_keys  = ["ctrl", "c"]
        selall_keys = ["ctrl", "a"]

    skills.append(skill(
        name="copy_all_to_clipboard",
        description="Select all and copy to clipboard",
        tags=["clipboard", "copy", "utility"],
        domain="utility",
        steps=[
            step("keyboard", "hotkey", "Select all", wait_ms=150, keys=selall_keys),
            step("keyboard", "hotkey", "Copy",        wait_ms=150, keys=copy_keys),
        ],
    ))

    # ── 13. PASTE FROM CLIPBOARD ─────────────────────────────────────────────
    paste_keys = ["command", "v"] if is_mac else ["ctrl", "v"]
    skills.append(skill(
        name="paste_from_clipboard",
        description="Paste content from the clipboard",
        tags=["clipboard", "paste", "utility"],
        domain="utility",
        steps=[
            step("keyboard", "hotkey", "Paste", wait_ms=150, keys=paste_keys),
        ],
    ))

    # ── 14. UNDO ─────────────────────────────────────────────────────────────
    undo_keys = ["command", "z"] if is_mac else ["ctrl", "z"]
    skills.append(skill(
        name="undo",
        description="Undo the last action",
        tags=["undo", "edit", "utility"],
        domain="utility",
        steps=[
            step("keyboard", "hotkey", "Undo", wait_ms=150, keys=undo_keys),
        ],
    ))

    # ── 15. SAVE FILE ─────────────────────────────────────────────────────────
    save_keys = ["command", "s"] if is_mac else ["ctrl", "s"]
    skills.append(skill(
        name="save_file",
        description="Save the current file",
        tags=["save", "file", "editor"],
        domain="productivity",
        steps=[
            step("keyboard", "hotkey", "Save file", wait_ms=200, keys=save_keys),
        ],
    ))

    # ── 16. OPEN NEW TERMINAL TAB ─────────────────────────────────────────────
    if is_mac:
        new_tab_steps = [
            step("keyboard", "hotkey", "New tab in terminal", wait_ms=300, keys=["command", "t"]),
        ]
    elif is_windows:
        # Windows Terminal: Ctrl+Shift+T opens new tab
        new_tab_steps = [
            step("keyboard", "hotkey", "New tab in Windows Terminal", wait_ms=300, keys=["ctrl", "shift", "t"]),
        ]
    else:
        # GNOME Terminal: Ctrl+Shift+T
        new_tab_steps = [
            step("keyboard", "hotkey", "New tab in GNOME Terminal", wait_ms=300, keys=["ctrl", "shift", "t"]),
        ]

    skills.append(skill(
        name="new_terminal_tab",
        description="Open a new tab in the current terminal",
        tags=["terminal", "tab", "dev"],
        steps=new_tab_steps,
    ))

    # ── 17. SEARCH IN FILE (Find) ─────────────────────────────────────────────
    find_keys = ["command", "f"] if is_mac else ["ctrl", "f"]
    skills.append(skill(
        name="search_in_file",
        description="Open the find/search bar in the current window",
        tags=["search", "find", "editor"],
        domain="productivity",
        steps=[
            step("keyboard", "hotkey", "Open find bar", wait_ms=200, keys=find_keys),
        ],
    ))

    # ── 18. GIT PULL ─────────────────────────────────────────────────────────
    skills.append(skill(
        name="git_pull",
        description="Pull the latest changes from the remote repository",
        tags=["git", "pull", "version-control"],
        steps=[
            *open_terminal_steps("git_pull"),
            step("keyboard", "type_text", "Type git pull", wait_ms=200, text="git pull"),
            step("keyboard", "press_key", "Execute",        wait_ms=3000, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 19. GIT CHECKOUT BRANCH (parameterized) ──────────────────────────────
    skills.append(skill(
        name="git_checkout_branch",
        description="Switch to git branch {branch_name}",
        tags=["git", "branch", "version-control"],
        parameters=["branch_name"],
        steps=[
            *open_terminal_steps("git_checkout"),
            step("keyboard", "type_text", "Type checkout command", wait_ms=200, text="git checkout {branch_name}"),
            step("keyboard", "press_key", "Execute",               wait_ms=800, checkpoint=True, key=ENTER_KEY),
        ],
    ))

    # ── 20. OS-SPECIFIC: Close window ─────────────────────────────────────────
    if is_mac:
        close_keys = ["command", "w"]
        close_desc = "Close the current window (Cmd+W)"
    else:
        close_keys = ["alt", "f4"]
        close_desc = "Close the current window (Alt+F4)"

    skills.append(skill(
        name="close_window",
        description="Close the current window",
        tags=["window", "close", "navigation"],
        steps=[
            step("keyboard", "hotkey", close_desc, wait_ms=200, keys=close_keys),
        ],
    ))

    return skills


# ──────────────────────────────────────────────────────────────────────────────
# BOOTSTRAP RUNNER
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print(f"\n🤖 Ultron Skill Bootstrap  [{OS}]")
    print("=" * 50)

    # ── Permission pre-flight ──────────────────────────────────────────────────
    print("\n📋 Pre-flight check:")
    perms_ok = check_permissions()
    if not perms_ok:
        print("\n⚠️  One or more prerequisites are missing.")
        print("   Skills will be saved but may fail at runtime.")
        answer = input("\n   Continue anyway? [y/N] ").strip().lower()
        if answer != "y":
            print("Aborted. Fix the issues above, then re-run.")
            sys.exit(1)
    else:
        print("\n   All prerequisites OK ✓\n")

    # ── Build OS-specific skill set ────────────────────────────────────────────
    skills = build_skills(OS)
    print(f"📦 {len(skills)} skills prepared for {OS}\n")

    # ── Save to library ────────────────────────────────────────────────────────
    try:
        library = SkillLibrary()
    except Exception as e:
        print(f"❌ Failed to initialize SkillLibrary: {e}")
        print("   Make sure you're running from the project root and dependencies are installed.")
        sys.exit(1)

    existing = {s.name for s in library.list_skills()}
    added, skipped = [], []

    for s in skills:
        if s.name in existing:
            skipped.append(s.name)
            continue
        try:
            library.save_skill(s)
            added.append(s.name)
            print(f"  ✅  {s.name:35s}  {s.description}")
        except Exception as e:
            print(f"  ❌  {s.name:35s}  ERROR: {e}")

    print()
    if added:
        print(f"✨ Added {len(added)} skill(s).")
    if skipped:
        print(f"⏭️  Skipped {len(skipped)} already-existing: {', '.join(skipped)}")

    total = len(library.list_skills())
    print(f"\n📚 Skill library now has {total} skill(s) total.")

    # ── Platform-appropriate example commands ──────────────────────────────────
    print("\nTry them:")
    print("  ultron agent run 'open terminal'")
    print("  ultron agent run 'run tests'")
    print("  ultron agent run 'commit my changes with message fix: config'")
    if OS == "Darwin":
        print("  ultron agent run 'open /Users/you/projects/ultron in vs code'")
    elif OS == "Windows":
        print("  ultron agent run 'open C:\\\\Users\\\\you\\\\projects\\\\ultron in vs code'")
    else:
        print("  ultron agent run 'open /home/you/projects/ultron in vs code'")
    print("  ultron agent run 'open localhost 8000 in browser'")
    print("  ultron agent skills list")
    print()


if __name__ == "__main__":
    main()
