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

    def call_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: Optional[str] = None,
        max_tokens: int = 4096,
    ):
        """Call Claude with tool definitions and return the raw message response.

        Used by the Orchestrator's ReAct loop. Returns the full Anthropic
        Message object so the caller can inspect tool_use blocks and
        manage the conversation history itself.

        Args:
            messages: Full conversation history in Anthropic format.
            tools: List of tool definitions (Anthropic tool schema format).
            system: System prompt.
            max_tokens: Max tokens for this call.

        Returns:
            anthropic.types.Message — caller inspects .content for tool_use blocks.
        """
        try:
            return self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system or "You are a helpful assistant.",
                tools=tools,
                messages=messages,
            )
        except APIConnectionError as e:
            raise RuntimeError(f"Anthropic API connection failed: {e}") from e
        except RateLimitError as e:
            raise RuntimeError(f"Anthropic API rate limit: {e}") from e
        except APIStatusError as e:
            raise RuntimeError(f"Anthropic API error ({e.status_code}): {e.message}") from e
        except Exception as e:
            raise RuntimeError(f"Tool-use call failed: {e}") from e

    def generate_with_image(
        self,
        prompt: str,
        image_b64: str,
        image_media_type: str = "image/png",
        system: Optional[str] = None,
    ) -> str:
        """Generate text from a prompt + screenshot (vision capability).

        Used by the DiscoveryLoop to analyze screen state and decide
        the next action. Only called at checkpoint moments, not every step.

        Args:
            prompt: The text prompt.
            image_b64: Base64-encoded image data.
            image_media_type: MIME type of the image.
            system: Optional system prompt.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If the API call fails.
        """
        try:
            logger.debug(f"Vision call to Claude (model={self.model})")

            message = self.client.messages.create(
                model=self.model,
                max_tokens=256,  # Keep vision responses short — single action only
                system=system or "You control a computer. Reply with exactly one action line.",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": image_media_type,
                                    "data": image_b64,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )

            response_text = message.content[0].text
            logger.debug(f"Vision response: {response_text[:100]}")
            return response_text

        except APIConnectionError as e:
            raise RuntimeError(f"Vision API connection failed: {e}") from e
        except RateLimitError as e:
            raise RuntimeError(f"Vision API rate limit: {e}") from e
        except APIStatusError as e:
            raise RuntimeError(f"Vision API error ({e.status_code}): {e.message}") from e
        except Exception as e:
            raise RuntimeError(f"Vision generation error: {e}") from e
