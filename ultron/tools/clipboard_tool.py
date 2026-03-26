"""Clipboard access tool using pyperclip."""

import logging
import pyautogui
import pyperclip
from ultron.models import ToolResult
from ultron.config import UltronConfig
from ultron.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Configure pyautogui
pyautogui.FAILSAFE = UltronConfig.TOOLS_FAILSAFE
pyautogui.PAUSE = UltronConfig.TOOLS_DEFAULT_DELAY


class ClipboardTool(BaseTool):
    """Clipboard access using pyperclip."""

    name = "clipboard"
    description = "Copy text to clipboard, paste from clipboard, and clear clipboard"

    def copy(self, text: str) -> ToolResult:
        """Copy text to clipboard."""
        try:
            logger.info(f"Copying text to clipboard ({len(text)} characters)")
            pyperclip.copy(text)
            return ToolResult(success=True, output=f"Copied {len(text)} characters to clipboard")
        except Exception as e:
            logger.error(f"Error copying to clipboard: {e}")
            return ToolResult(success=False, error=str(e))

    def paste(self) -> ToolResult:
        """Get current clipboard content."""
        try:
            logger.info("Pasting from clipboard")
            text = pyperclip.paste()
            logger.info(f"Pasted {len(text)} characters from clipboard")
            return ToolResult(success=True, output=text)
        except Exception as e:
            logger.error(f"Error pasting from clipboard: {e}")
            return ToolResult(success=False, error=str(e))

    def clear(self) -> ToolResult:
        """Clear clipboard."""
        try:
            logger.info("Clearing clipboard")
            pyperclip.copy("")
            return ToolResult(success=True, output="Clipboard cleared")
        except Exception as e:
            logger.error(f"Error clearing clipboard: {e}")
            return ToolResult(success=False, error=str(e))

    def get_capabilities(self) -> list[str]:
        """Return list of capabilities."""
        return [
            "copy",
            "paste",
            "clear",
        ]

    def execute(self, **kwargs) -> ToolResult:
        """Execute clipboard action based on 'action' parameter."""
        action = kwargs.pop("action", None)

        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter")

        try:
            if action == "copy":
                text = kwargs.get("text", "")
                return self.copy(text)

            elif action == "paste":
                return self.paste()

            elif action == "clear":
                return self.clear()

            else:
                return ToolResult(success=False, error=f"Unknown action: {action}")

        except Exception as e:
            logger.error(f"Error executing clipboard action {action}: {e}")
            return ToolResult(success=False, error=str(e))
