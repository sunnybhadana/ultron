#!/usr/bin/env python3
"""
create_app_bundle.py — Package Ultron as a proper macOS .app bundle.

WHY THIS EXISTS
---------------
When you run `ultron` from Terminal.app or VS Code's integrated terminal,
macOS attributes all Accessibility and Screen Recording permission requests
to the *host terminal app* — not to Ultron. So you end up granting
permission separately to Terminal, iTerm2, VS Code, etc.

This script creates Ultron.app — a real macOS application bundle with its
own bundle ID (com.ultron.agent). Once installed, macOS asks for permission
once and shows "Ultron" in System Settings, regardless of which terminal
launched it.

HOW IT WORKS
------------
  Ultron.app/
    Contents/
      Info.plist          ← declares bundle ID = com.ultron.agent
      MacOS/
        Ultron            ← thin shell launcher: exec's your venv Python
      Resources/
        ultron.icns       ← (created as placeholder if icon not found)

The shell launcher uses `exec` to *replace* itself with the Python process,
so the running process inherits Ultron.app's identity in the macOS TCC
permission system.

USAGE
-----
  python create_app_bundle.py              # creates Ultron.app in project root
  python create_app_bundle.py --install    # also installs to ~/Applications/
  python create_app_bundle.py --install-system  # installs to /Applications/ (needs sudo)
"""

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

BUNDLE_ID      = "com.ultron.agent"
APP_NAME       = "Ultron"
APP_VERSION    = "1.0.0"
APP_SHORT_VER  = "1.0"

# The shell script that lives at Ultron.app/Contents/MacOS/Ultron
# It locates the project's Python interpreter and execs into it.
# Using exec means the Python process *replaces* the shell process —
# macOS TCC sees it as launched from Ultron.app, not from the shell.
LAUNCHER_SCRIPT = """\
#!/bin/bash
# Ultron.app launcher
# Finds the project Python (venv) and exec's into it so macOS TCC
# attributes permissions to Ultron.app, not to the calling terminal.

# The project root is three levels up from MacOS/Ultron:
#   Ultron.app/Contents/MacOS/Ultron  →  ../../..  →  project root
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# ── Load .env from project root ────────────────────────────────────────────
# This lets you set PYTHON_BIN=python3.10 (or any path) in your .env file.
ENV_FILE="$PROJ_DIR/.env"
if [ -f "$ENV_FILE" ]; then
    # Export only lines that look like KEY=value (skip comments and blanks)
    set -a
    # shellcheck disable=SC1090
    source <(grep -E '^[A-Z_][A-Z0-9_]*=' "$ENV_FILE")
    set +a
fi

# ── Locate Python ───────────────────────────────────────────────────────────
# Priority order:
#   1. PYTHON_BIN from .env  (e.g. PYTHON_BIN=python3.10)
#   2. venv inside project root (.venv/ or venv/)
#   3. python3 on PATH
PYTHON=""

if [ -n "$PYTHON_BIN" ]; then
    # Resolve relative paths against the project root
    case "$PYTHON_BIN" in
        /*) PYTHON="$PYTHON_BIN" ;;          # absolute path — use as-is
        *)  PYTHON="$(command -v "$PYTHON_BIN" 2>/dev/null)" ;;  # name on PATH
    esac
    if [ ! -x "$PYTHON" ]; then
        PYTHON=""   # not found — fall through to venv search
    fi
fi

if [ -z "$PYTHON" ]; then
    for candidate in \\
        "$PROJ_DIR/.venv/bin/python3" \\
        "$PROJ_DIR/venv/bin/python3" \\
        "$PROJ_DIR/.venv/bin/python" \\
        "$PROJ_DIR/venv/bin/python"
    do
        if [ -x "$candidate" ]; then
            PYTHON="$candidate"
            break
        fi
    done
fi

if [ -z "$PYTHON" ]; then
    PYTHON="$(command -v python3 2>/dev/null)"
fi

if [ -z "$PYTHON" ]; then
    osascript -e 'display alert "Ultron: Python not found" message "Could not find Python 3. Set PYTHON_BIN=python3.10 in your .env file, or create a venv at .venv/ inside the project directory." as critical'
    exit 1
fi

# Change to project root so relative paths (ultron_data/, .env) resolve correctly
cd "$PROJ_DIR"

# Default to 'ui' when launched with no arguments (e.g. double-clicked from Finder)
# Pass-through any explicit args when invoked from the terminal.
if [ $# -eq 0 ]; then
    exec "$PYTHON" -m ultron ui
else
    exec "$PYTHON" -m ultron "$@"
fi
"""

# Info.plist — declares the app's identity to macOS
# The NSUsageDescription keys are shown in the System Settings permission dialogs.
INFO_PLIST = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
    "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>

    <!-- Identity -->
    <key>CFBundleIdentifier</key>
    <string>{bundle_id}</string>

    <key>CFBundleName</key>
    <string>{app_name}</string>

    <key>CFBundleDisplayName</key>
    <string>{app_name} Agent</string>

    <key>CFBundleExecutable</key>
    <string>{app_name}</string>

    <key>CFBundleVersion</key>
    <string>{version}</string>

    <key>CFBundleShortVersionString</key>
    <string>{short_version}</string>

    <key>CFBundlePackageType</key>
    <string>APPL</string>

    <key>CFBundleSignature</key>
    <string>????</string>

    <!-- Minimum macOS — 13.0 = Ventura (System Settings layout) -->
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>

    <!-- Allow running from any location (not just /Applications) -->
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.developer-tools</string>

    <!-- Run as a background agent — no Dock icon, no menu bar
         Set to false if you want a normal foreground app experience -->
    <key>LSUIElement</key>
    <true/>

    <!-- ── Permission usage descriptions ──────────────────────────────────
         These strings appear in the System Settings permission dialogs.
         macOS requires them to be present for the permission request to work. -->

    <key>NSAccessibilityUsageDescription</key>
    <string>Ultron needs Accessibility access to control the keyboard and mouse for desktop automation tasks — clicking buttons, typing text, and navigating windows on your behalf.</string>

    <key>NSScreenCaptureUsageDescription</key>
    <string>Ultron needs Screen Recording access to take screenshots used for visual verification during automated tasks, and to power the vision agent that reads your screen.</string>

    <key>NSAppleEventsUsageDescription</key>
    <string>Ultron needs Apple Events access to send commands to other applications (e.g., opening a URL in Safari, or querying System Events).</string>

    <!-- Allow Ultron to be launched from the command line / as a helper -->
    <key>LSBackgroundOnly</key>
    <false/>

</dict>
</plist>
""".format(
    bundle_id=BUNDLE_ID,
    app_name=APP_NAME,
    version=APP_VERSION,
    short_version=APP_SHORT_VER,
)

# ──────────────────────────────────────────────────────────────────────────────
# Bundle builder
# ──────────────────────────────────────────────────────────────────────────────

def create_bundle(project_root: Path, output_dir: Path) -> Path:
    """Build Ultron.app at output_dir/Ultron.app and return its path."""

    app_path     = output_dir / f"{APP_NAME}.app"
    contents     = app_path / "Contents"
    macos_dir    = contents / "MacOS"
    resources    = contents / "Resources"
    executable   = macos_dir / APP_NAME
    plist_path   = contents / "Info.plist"

    # ── Clean up old bundle ────────────────────────────────────────────────
    if app_path.exists():
        print(f"  ↺  Removing old bundle at {app_path}")
        shutil.rmtree(app_path)

    # ── Create directory structure ─────────────────────────────────────────
    macos_dir.mkdir(parents=True)
    resources.mkdir(parents=True)

    # ── Write Info.plist ───────────────────────────────────────────────────
    plist_path.write_text(INFO_PLIST, encoding="utf-8")
    print(f"  ✓  Info.plist  (bundle ID: {BUNDLE_ID})")

    # ── Write launcher shell script ────────────────────────────────────────
    executable.write_text(LAUNCHER_SCRIPT, encoding="utf-8")
    # Make executable
    executable.chmod(
        executable.stat().st_mode
        | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    print(f"  ✓  Launcher    {executable}")

    # ── Create a minimal placeholder icon (icns) ───────────────────────────
    # Try to find an existing icon in the project; otherwise create a simple one.
    icon_path = resources / "ultron.icns"
    existing_icon = _find_project_icon(project_root)
    if existing_icon:
        shutil.copy(existing_icon, icon_path)
        print(f"  ✓  Icon        (copied from {existing_icon.name})")
    else:
        _create_placeholder_icon(icon_path)
        print(f"  ✓  Icon        (placeholder created)")

    print(f"\n  📦  Bundle created: {app_path}")
    return app_path


def _find_project_icon(project_root: Path) -> Path | None:
    """Look for an existing icon file in the project."""
    for name in ["ultron.icns", "icon.icns", "logo.icns",
                 "ultron.png",  "icon.png",  "logo.png"]:
        p = project_root / name
        if p.exists():
            return p
    return None


def _create_placeholder_icon(dest: Path):
    """Create a 1-byte placeholder .icns (macOS will use a default icon)."""
    # A proper icns requires the iconutil tool or a PNG conversion pipeline.
    # We write a minimal placeholder so the bundle is structurally valid.
    # macOS falls back to a generic app icon when the icns is malformed.
    dest.write_bytes(b"icns\x00\x00\x00\x08")


# ──────────────────────────────────────────────────────────────────────────────
# Install helpers
# ──────────────────────────────────────────────────────────────────────────────

def install_bundle(app_path: Path, target_dir: Path) -> Path:
    """Copy Ultron.app to target_dir and launch it once to register with macOS."""

    dest = target_dir / app_path.name
    target_dir.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"  ↺  Replacing existing {dest}")
        shutil.rmtree(dest)

    shutil.copytree(app_path, dest)
    print(f"  ✓  Installed to {dest}")

    # Launch once so macOS registers the bundle in its app database
    # This is needed before TCC permission requests will show "Ultron" by name.
    print("  ↺  Launching once to register with macOS Launch Services…")
    try:
        subprocess.Popen(["open", str(dest)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        import time; time.sleep(1.5)
        # Quit immediately — we just needed the registration
        subprocess.run(
            ["osascript", "-e",
             f'tell application "{APP_NAME}" to quit'],
            capture_output=True, timeout=5,
        )
    except Exception as e:
        print(f"  ⚠  Could not auto-launch (launch manually once): {e}")

    return dest


def print_next_steps(app_path: Path):
    """Print the permission-granting instructions."""
    print()
    print("─" * 62)
    print("  Next steps — grant permissions to Ultron")
    print("─" * 62)
    print()
    print("  1. Open System Settings → Privacy & Security → Accessibility")
    print("       Click '+', navigate to Applications → Ultron.app")
    print()
    print("  2. Open System Settings → Privacy & Security")
    print("       → Screen & System Audio Recording")
    print("       Click '+', navigate to Applications → Ultron.app")
    print()
    print("  Quick-open commands:")
    print("    open 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility'")
    print("    open 'x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture'")
    print()
    print("  After granting permissions, run:")
    print("    ultron doctor          # verify everything is working")
    print("─" * 62)


# ──────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def main():
    if platform.system() != "Darwin":
        print("❌  This script is macOS-only.")
        print("    On Linux/Windows, pyautogui doesn't need a special app bundle.")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="Create the Ultron macOS app bundle for proper permission management."
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install Ultron.app to ~/Applications/ after building",
    )
    parser.add_argument(
        "--install-system",
        action="store_true",
        help="Install Ultron.app to /Applications/ (may require sudo)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Directory to write Ultron.app into (default: project root)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.resolve()
    output_dir   = args.output or project_root

    print()
    print("🤖  Ultron App Bundle Creator")
    print("=" * 50)
    print(f"    Bundle ID  : {BUNDLE_ID}")
    print(f"    App name   : {APP_NAME}.app")
    print(f"    Project    : {project_root}")
    print(f"    Output     : {output_dir}")
    print()

    # ── Build ─────────────────────────────────────────────────────────────
    print("Building bundle…")
    app_path = create_bundle(project_root, output_dir)

    # ── Install ───────────────────────────────────────────────────────────
    if args.install_system:
        target = Path("/Applications")
        print(f"\nInstalling to {target}…")
        installed = install_bundle(app_path, target)
        print_next_steps(installed)

    elif args.install:
        target = Path.home() / "Applications"
        print(f"\nInstalling to {target}…")
        installed = install_bundle(app_path, target)
        print_next_steps(installed)

    else:
        print()
        print("  Bundle is at:")
        print(f"    {app_path}")
        print()
        print("  To install and register it with macOS, run one of:")
        print("    python create_app_bundle.py --install          # → ~/Applications/")
        print("    python create_app_bundle.py --install-system   # → /Applications/ (sudo)")
        print()
        print_next_steps(app_path)


if __name__ == "__main__":
    main()
