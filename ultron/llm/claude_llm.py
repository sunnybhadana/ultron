"""Claude LLM provider using Anthropic SDK."""

import logging
from typing import Optional
from anthropic import Anthropic, APIConnectionError, RateLimitError, APIStatusError

from ultron.llm.base import LLMProvider
from ultron.config import UltronConfig

logger = logging.getLogger(__name__)


class ClaudeLLM(LLMProvider):
    """LLM provider using Claude (Anthropic)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = 2048,
    ):
        """Initialize Claude LLM.

        Args:
            api_key: Anthropic API key. Defaults to config value.
            model: Model name. Defaults to config value.
            max_tokens: Maximum tokens in response.

        Raises:
            ValueError: If API key is not provided and not in config.
        """
        self.api_key = api_key or UltronConfig.ANTHROPIC_API_KEY
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Set it in environment or pass as argument."
            )

        self.model = model or UltronConfig.LLM_MODEL
        self.max_tokens = max_tokens
        self.client = Anthropic(api_key=self.api_key)

        logger.info(f"Initialized ClaudeLLM with model: {self.model}")

    def generate(self, prompt: str, system: str = None) -> str:
        """Generate text using Claude.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If the API call fails.
        """
        try:
            logger.debug(f"Generating with Claude (model={self.model})")

            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system if system else "You are a helpful assistant.",
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )

            response_text = message.content[0].text
            logger.debug(f"Claude response received ({len(response_text)} chars)")

            return response_text

        except APIConnectionError as e:
            error_msg = f"Failed to connect to Anthropic API: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        except RateLimitError as e:
            error_msg = f"Anthropic API rate limit exceeded: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        except APIStatusError as e:
            error_msg = f"Anthropic API error (status {e.status_code}): {e.message}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        except Exception as e:
            error_msg = f"Unexpected error during Claude generation: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e
