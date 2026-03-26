"""Keyboard control tool using PyAutoGUI."""

import logging
import pyautogui
from ultron.models import ToolResult
from ultron.config import UltronConfig
from ultron.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Configure pyautogui
pyautogui.FAILSAFE = UltronConfig.TOOLS_FAILSAFE
pyautogui.PAUSE = UltronConfig.TOOLS_DEFAULT_DELAY


class KeyboardTool(BaseTool):
    """Full keyboard control using pyautogui."""

    name = "keyboard"
    description = "Control keyboard input including typing text, pressing keys, and hotkey combinations"

    def type_text(self, text: str, interval: float = 0.05) -> ToolResult:
        """Type text character by character."""
        try:
            logger.info(f"Typing text: {text[:50]}..." if len(text) > 50 else f"Typing text: {text}")
            pyautogui.typewrite(text, interval=interval)
            return ToolResult(success=True, output=f"Typed {len(text)} characters")
        except Exception as e:
            logger.error(f"Error typing text: {e}")
            return ToolResult(success=False, error=str(e))

    def press_key(self, key: str) -> ToolResult:
        """Press a single key (enter, tab, escape, etc.)."""
        try:
            logger.info(f"Pressing key: {key}")
            pyautogui.press(key)
            return ToolResult(success=True, output=f"Pressed key: {key}")
        except Exception as e:
            logger.error(f"Error pressing key: {e}")
            return ToolResult(success=False, error=str(e))

    def hotkey(self, *keys) -> ToolResult:
        """Press key combination (e.g., ctrl+c, alt+tab)."""
        try:
            logger.info(f"Pressing hotkey: {'+'.join(keys)}")
            pyautogui.hotkey(*keys)
            return ToolResult(success=True, output=f"Pressed hotkey: {'+'.join(keys)}")
        except Exception as e:
            logger.error(f"Error pressing hotkey: {e}")
            return ToolResult(success=False, error=str(e))

    def key_down(self, key: str) -> ToolResult:
        """Hold down a key."""
        try:
            logger.info(f"Holding down key: {key}")
            pyautogui.keyDown(key)
            return ToolResult(success=True, output=f"Holding down key: {key}")
        except Exception as e:
            logger.error(f"Error holding down key: {e}")
            return ToolResult(success=False, error=str(e))

    def key_up(self, key: str) -> ToolResult:
        """Release a held-down key."""
        try:
            logger.info(f"Releasing key: {key}")
            pyautogui.keyUp(key)
            return ToolResult(success=True, output=f"Released key: {key}")
        except Exception as e:
            logger.error(f"Error releasing key: {e}")
            return ToolResult(success=False, error=str(e))

    def get_capabilities(self) -> list[str]:
        """Return list of capabilities."""
        return [
            "type_text",
            "press_key",
            "hotkey",
            "key_down",
            "key_up",
        ]

    def execute(self, **kwargs) -> ToolResult:
        """Execute keyboard action based on 'action' parameter."""
        action = kwargs.pop("action", None)

        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter")

        try:
            if action == "type_text":
                text = kwargs.get("text", "")
                interval = kwargs.get("interval", 0.05)
                return self.type_text(text, interval)

            elif action == "press_key":
                key = kwargs.get("key", "")
                return self.press_key(key)

            elif action == "hotkey":
                keys = kwargs.get("keys", [])
                return self.hotkey(*keys)

            elif action == "key_down":
                key = kwargs.get("key", "")
                return self.key_down(key)

            elif action == "key_up":
                key = kwargs.get("key", "")
                return self.key_up(key)

            else:
                return ToolResult(success=False, error=f"Unknown action: {action}")

        except Exception as e:
            logger.error(f"Error executing keyboard action {action}: {e}")
            return ToolResult(success=False, error=str(e))
