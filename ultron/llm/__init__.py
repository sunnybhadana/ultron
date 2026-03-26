"""LLM providers for Ultron."""

import logging
from typing import Optional

from ultron.llm.base import LLMProvider
from ultron.llm.claude_llm import ClaudeLLM
from ultron.llm.ollama_llm import OllamaLLM
from ultron.config import UltronConfig

logger = logging.getLogger(__name__)


def get_llm_provider(provider: str = None) -> LLMProvider:
    """Factory function to get an LLM provider instance.

    Args:
        provider: Name of the provider ("claude", "ollama").
                  Defaults to config value if not specified.

    Returns:
        An initialized LLMProvider instance.

    Raises:
        ValueError: If provider is not supported.
    """
    provider = provider or UltronConfig.LLM_PROVIDER

    if provider.lower() == "claude":
        logger.info("Loading Claude LLM provider")
        return ClaudeLLM()

    elif provider.lower() == "ollama":
        logger.info("Loading Ollama LLM provider")
        return OllamaLLM()

    else:
        raise ValueError(
            f"Unknown LLM provider: {provider}. "
            "Supported providers: claude, ollama"
        )


__all__ = [
    "LLMProvider",
    "ClaudeLLM",
    "OllamaLLM",
    "get_llm_provider",
]
