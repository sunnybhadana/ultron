"""Mouse control tool using PyAutoGUI."""

import logging
import pyautogui
from ultron.models import ToolResult
from ultron.config import UltronConfig
from ultron.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Configure pyautogui
pyautogui.FAILSAFE = UltronConfig.TOOLS_FAILSAFE
pyautogui.PAUSE = UltronConfig.TOOLS_DEFAULT_DELAY


class MouseTool(BaseTool):
    """Full mouse control using pyautogui."""

    name = "mouse"
    description = "Control mouse movement, clicking, dragging, and scrolling"

    def move(self, x: int, y: int, duration: float = 0.25) -> ToolResult:
        """Move cursor to position."""
        try:
            logger.info(f"Moving cursor to ({x}, {y})")
            pyautogui.moveTo(x, y, duration=duration)
            return ToolResult(success=True, output=f"Moved to ({x}, {y})")
        except Exception as e:
            logger.error(f"Error moving cursor: {e}")
            return ToolResult(success=False, error=str(e))

    def click(self, x: int = None, y: int = None, button: str = "left", clicks: int = 1) -> ToolResult:
        """Click at position."""
        try:
            if x is not None and y is not None:
                logger.info(f"Clicking at ({x}, {y}) with button {button} ({clicks} times)")
                pyautogui.click(x, y, clicks=clicks, button=button)
            else:
                logger.info(f"Clicking with button {button} at current position ({clicks} times)")
                pyautogui.click(clicks=clicks, button=button)
            return ToolResult(success=True, output=f"Clicked at ({x}, {y})")
        except Exception as e:
            logger.error(f"Error clicking: {e}")
            return ToolResult(success=False, error=str(e))

    def double_click(self, x: int = None, y: int = None) -> ToolResult:
        """Double-click at position."""
        try:
            if x is not None and y is not None:
                logger.info(f"Double-clicking at ({x}, {y})")
                pyautogui.doubleClick(x, y)
            else:
                logger.info(f"Double-clicking at current position")
                pyautogui.doubleClick()
            return ToolResult(success=True, output=f"Double-clicked at ({x}, {y})")
        except Exception as e:
            logger.error(f"Error double-clicking: {e}")
            return ToolResult(success=False, error=str(e))

    def right_click(self, x: int = None, y: int = None) -> ToolResult:
        """Right-click at position."""
        try:
            if x is not None and y is not None:
                logger.info(f"Right-clicking at ({x}, {y})")
                pyautogui.rightClick(x, y)
            else:
                logger.info(f"Right-clicking at current position")
                pyautogui.rightClick()
            return ToolResult(success=True, output=f"Right-clicked at ({x}, {y})")
        except Exception as e:
            logger.error(f"Error right-clicking: {e}")
            return ToolResult(success=False, error=str(e))

    def drag(self, start_x: int, start_y: int, end_x: int, end_y: int, duration: float = 0.5) -> ToolResult:
        """Drag and drop from start position to end position."""
        try:
            logger.info(f"Dragging from ({start_x}, {start_y}) to ({end_x}, {end_y})")
            pyautogui.drag(end_x - start_x, end_y - start_y, duration=duration)
            return ToolResult(success=True, output=f"Dragged from ({start_x}, {start_y}) to ({end_x}, {end_y})")
        except Exception as e:
            logger.error(f"Error dragging: {e}")
            return ToolResult(success=False, error=str(e))

    def scroll(self, clicks: int, x: int = None, y: int = None) -> ToolResult:
        """Scroll wheel up (positive clicks) or down (negative clicks)."""
        try:
            logger.info(f"Scrolling {clicks} clicks at ({x}, {y})")
            pyautogui.scroll(clicks, x=x, y=y)
            return ToolResult(success=True, output=f"Scrolled {clicks} clicks")
        except Exception as e:
            logger.error(f"Error scrolling: {e}")
            return ToolResult(success=False, error=str(e))

    def get_position(self) -> ToolResult:
        """Get current cursor position."""
        try:
            x, y = pyautogui.position()
            logger.info(f"Current cursor position: ({x}, {y})")
            return ToolResult(success=True, output={"x": x, "y": y})
        except Exception as e:
            logger.error(f"Error getting cursor position: {e}")
            return ToolResult(success=False, error=str(e))

    def get_capabilities(self) -> list[str]:
        """Return list of capabilities."""
        return [
            "move",
            "click",
            "double_click",
            "right_click",
            "drag",
            "scroll",
            "get_position",
        ]

    def execute(self, **kwargs) -> ToolResult:
        """Execute mouse action based on 'action' parameter."""
        action = kwargs.pop("action", None)

        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter")

        try:
            if action == "move":
                x = kwargs.get("x")
                y = kwargs.get("y")
                duration = kwargs.get("duration", 0.25)
                return self.move(x, y, duration)

            elif action == "click":
                x = kwargs.get("x")
                y = kwargs.get("y")
                button = kwargs.get("button", "left")
                clicks = kwargs.get("clicks", 1)
                return self.click(x, y, button, clicks)

            elif action == "double_click":
                x = kwargs.get("x")
                y = kwargs.get("y")
                return self.double_click(x, y)

            elif action == "right_click":
                x = kwargs.get("x")
                y = kwargs.get("y")
                return self.right_click(x, y)

            elif action == "drag":
                start_x = kwargs.get("start_x")
                start_y = kwargs.get("start_y")
                end_x = kwargs.get("end_x")
                end_y = kwargs.get("end_y")
                duration = kwargs.get("duration", 0.5)
                return self.drag(start_x, start_y, end_x, end_y, duration)

            elif action == "scroll":
                clicks = kwargs.get("clicks")
                x = kwargs.get("x")
                y = kwargs.get("y")
                return self.scroll(clicks, x, y)

            elif action == "get_position":
                return self.get_position()

            else:
                return ToolResult(success=False, error=f"Unknown action: {action}")

        except Exception as e:
            logger.error(f"Error executing mouse action {action}: {e}")
            return ToolResult(success=False, error=str(e))
