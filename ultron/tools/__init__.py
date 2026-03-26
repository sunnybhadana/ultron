"""Tools module - Desktop automation tools registry and discovery."""

import logging
from typing import Optional
from ultron.tools.base import BaseTool
from ultron.tools.keyboard_tool import KeyboardTool
from ultron.tools.mouse_tool import MouseTool
from ultron.tools.screen_tool import ScreenTool
from ultron.tools.ocr_tool import OCRTool
from ultron.tools.window_tool import WindowTool
from ultron.tools.clipboard_tool import ClipboardTool
from ultron.models import ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Registry for managing desktop automation tools."""

    def __init__(self):
        """Initialize the tool registry and auto-discover tools."""
        self._tools: dict[str, BaseTool] = {}
        self._discover_tools()

    def _discover_tools(self):
        """Auto-discover and register all BaseTool subclasses."""
        # Manually register all tool classes
        tools = [
            KeyboardTool(),
            MouseTool(),
            ScreenTool(),
            OCRTool(),
            WindowTool(),
            ClipboardTool(),
        ]

        for tool in tools:
            if not hasattr(tool, "name") or not hasattr(tool, "description"):
                logger.warning(f"Skipping tool {tool.__class__.__name__} - missing name or description")
                continue
            self._tools[tool.name] = tool
            logger.info(f"Registered tool: {tool.name} - {tool.description}")

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict]:
        """Return list of all available tools with their metadata."""
        tools_list = []
        for name, tool in self._tools.items():
            tools_list.append({
                "name": tool.name,
                "description": tool.description,
                "capabilities": tool.get_capabilities(),
            })
        return sorted(tools_list, key=lambda t: t["name"])

    def execute_tool(self, name: str, **kwargs) -> ToolResult:
        """Execute a tool by name with given parameters."""
        tool = self.get_tool(name)
        if not tool:
            logger.error(f"Tool not found: {name}")
            return ToolResult(
                success=False,
                error=f"Tool not found: {name}. Available tools: {', '.join(self._tools.keys())}",
            )

        logger.info(f"Executing tool: {name} with kwargs: {kwargs}")
        try:
            return tool.execute(**kwargs)
        except Exception as e:
            logger.error(f"Error executing tool {name}: {e}")
            return ToolResult(success=False, error=str(e))

    def get_all_capabilities(self) -> dict[str, list[str]]:
        """Get all capabilities grouped by tool."""
        capabilities = {}
        for name, tool in self._tools.items():
            capabilities[name] = tool.get_capabilities()
        return capabilities


# Global tool registry instance
_global_registry: Optional[ToolRegistry] = None


def get_registry() -> ToolRegistry:
    """Get the global tool registry instance."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry


def get_tool(name: str) -> Optional[BaseTool]:
    """Convenience function to get a tool from the global registry."""
    return get_registry().get_tool(name)


def list_tools() -> list[dict]:
    """Convenience function to list all tools from the global registry."""
    return get_registry().list_tools()


def execute_tool(name: str, **kwargs) -> ToolResult:
    """Convenience function to execute a tool from the global registry."""
    return get_registry().execute_tool(name, **kwargs)


# Export public API
__all__ = [
    "BaseTool",
    "ToolRegistry",
    "KeyboardTool",
    "MouseTool",
    "ScreenTool",
    "OCRTool",
    "WindowTool",
    "ClipboardTool",
    "get_registry",
    "get_tool",
    "list_tools",
    "execute_tool",
]
