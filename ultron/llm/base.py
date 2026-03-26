"""Base class for LLM providers."""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, system: str = None) -> str:
        """Generate text based on a prompt.

        Args:
            prompt: The user prompt/question.
            system: Optional system prompt to set context.

        Returns:
            Generated text response from the LLM.

        Raises:
            RuntimeError: If the LLM fails to generate a response.
        """
        pass
