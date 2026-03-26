"""Base class for all desktop automation tools."""

from abc import ABC, abstractmethod
from ultron.models import ToolResult


class BaseTool(ABC):
    """Base class all tools must extend."""

    name: str
    description: str

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters."""
        pass

    @abstractmethod
    def get_capabilities(self) -> list[str]:
        """Return list of capabilities this tool provides."""
        pass
