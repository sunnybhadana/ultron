"""Window management tool using PyGetWindow."""

import logging
import pyautogui
from ultron.models import ToolResult
from ultron.config import UltronConfig
from ultron.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Configure pyautogui
pyautogui.FAILSAFE = UltronConfig.TOOLS_FAILSAFE
pyautogui.PAUSE = UltronConfig.TOOLS_DEFAULT_DELAY

try:
    import pygetwindow as gw
    HAS_PYGETWINDOW = True
except ImportError:
    HAS_PYGETWINDOW = False
    logger.warning("pygetwindow not available, window management will have limited functionality")


class WindowTool(BaseTool):
    """Window management using pygetwindow."""

    name = "window"
    description = "Manage windows including focus, resize, move, minimize, maximize, and close"

    def list_windows(self) -> ToolResult:
        """List all open windows."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info("Listing all open windows")
            windows = gw.getAllWindows()
            window_list = []
            for win in windows:
                window_list.append({
                    "title": win.title,
                    "x": win.left,
                    "y": win.top,
                    "width": win.width,
                    "height": win.height,
                    "isVisible": win.isVisible,
                    "isMinimized": win.isMinimized,
                    "isMaximized": win.isMaximized,
                })

            logger.info(f"Found {len(window_list)} windows")
            return ToolResult(success=True, output=window_list)
        except Exception as e:
            logger.error(f"Error listing windows: {e}")
            return ToolResult(success=False, error=str(e))

    def focus_window(self, title: str) -> ToolResult:
        """Bring window to front by title."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info(f"Focusing window: {title}")
            window = gw.getWindowsWithTitle(title)
            if not window:
                return ToolResult(success=False, error=f"Window not found: {title}")

            window[0].activate()
            return ToolResult(success=True, output=f"Focused window: {title}")
        except Exception as e:
            logger.error(f"Error focusing window: {e}")
            return ToolResult(success=False, error=str(e))

    def resize_window(self, title: str, width: int, height: int) -> ToolResult:
        """Resize window by title."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info(f"Resizing window '{title}' to {width}x{height}")
            window = gw.getWindowsWithTitle(title)
            if not window:
                return ToolResult(success=False, error=f"Window not found: {title}")

            window[0].resize(width, height)
            return ToolResult(success=True, output=f"Resized window '{title}' to {width}x{height}")
        except Exception as e:
            logger.error(f"Error resizing window: {e}")
            return ToolResult(success=False, error=str(e))

    def move_window(self, title: str, x: int, y: int) -> ToolResult:
        """Move window by title."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info(f"Moving window '{title}' to ({x}, {y})")
            window = gw.getWindowsWithTitle(title)
            if not window:
                return ToolResult(success=False, error=f"Window not found: {title}")

            window[0].moveTo(x, y)
            return ToolResult(success=True, output=f"Moved window '{title}' to ({x}, {y})")
        except Exception as e:
            logger.error(f"Error moving window: {e}")
            return ToolResult(success=False, error=str(e))

    def minimize_window(self, title: str) -> ToolResult:
        """Minimize window by title."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info(f"Minimizing window: {title}")
            window = gw.getWindowsWithTitle(title)
            if not window:
                return ToolResult(success=False, error=f"Window not found: {title}")

            window[0].minimize()
            return ToolResult(success=True, output=f"Minimized window: {title}")
        except Exception as e:
            logger.error(f"Error minimizing window: {e}")
            return ToolResult(success=False, error=str(e))

    def maximize_window(self, title: str) -> ToolResult:
        """Maximize window by title."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info(f"Maximizing window: {title}")
            window = gw.getWindowsWithTitle(title)
            if not window:
                return ToolResult(success=False, error=f"Window not found: {title}")

            window[0].maximize()
            return ToolResult(success=True, output=f"Maximized window: {title}")
        except Exception as e:
            logger.error(f"Error maximizing window: {e}")
            return ToolResult(success=False, error=str(e))

    def close_window(self, title: str) -> ToolResult:
        """Close window by title."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info(f"Closing window: {title}")
            window = gw.getWindowsWithTitle(title)
            if not window:
                return ToolResult(success=False, error=f"Window not found: {title}")

            window[0].close()
            return ToolResult(success=True, output=f"Closed window: {title}")
        except Exception as e:
            logger.error(f"Error closing window: {e}")
            return ToolResult(success=False, error=str(e))

    def get_active_window(self) -> ToolResult:
        """Get info about currently active window."""
        try:
            if not HAS_PYGETWINDOW:
                return ToolResult(
                    success=False,
                    error="pygetwindow not installed. Install with: pip install pygetwindow",
                )

            logger.info("Getting active window")
            window = gw.getActiveWindow()
            if not window:
                return ToolResult(success=False, error="Could not determine active window")

            return ToolResult(
                success=True,
                output={
                    "title": window.title,
                    "x": window.left,
                    "y": window.top,
                    "width": window.width,
                    "height": window.height,
                    "isVisible": window.isVisible,
                    "isMinimized": window.isMinimized,
                    "isMaximized": window.isMaximized,
                },
            )
        except Exception as e:
            logger.error(f"Error getting active window: {e}")
            return ToolResult(success=False, error=str(e))

    def get_capabilities(self) -> list[str]:
        """Return list of capabilities."""
        return [
            "list_windows",
            "focus_window",
            "resize_window",
            "move_window",
            "minimize_window",
            "maximize_window",
            "close_window",
            "get_active_window",
        ]

    def execute(self, **kwargs) -> ToolResult:
        """Execute window action based on 'action' parameter."""
        action = kwargs.pop("action", None)

        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter")

        try:
            if action == "list_windows":
                return self.list_windows()

            elif action == "focus_window":
                title = kwargs.get("title", "")
                return self.focus_window(title)

            elif action == "resize_window":
                title = kwargs.get("title", "")
                width = kwargs.get("width")
                height = kwargs.get("height")
                return self.resize_window(title, width, height)

            elif action == "move_window":
                title = kwargs.get("title", "")
                x = kwargs.get("x")
                y = kwargs.get("y")
                return self.move_window(title, x, y)

            elif action == "minimize_window":
                title = kwargs.get("title", "")
                return self.minimize_window(title)

            elif action == "maximize_window":
                title = kwargs.get("title", "")
                return self.maximize_window(title)

            elif action == "close_window":
                title = kwargs.get("title", "")
                return self.close_window(title)

            elif action == "get_active_window":
                return self.get_active_window()

            else:
                return ToolResult(success=False, error=f"Unknown action: {action}")

        except Exception as e:
            logger.error(f"Error executing window action {action}: {e}")
            return ToolResult(success=False, error=str(e))
