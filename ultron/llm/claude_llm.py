"""Claude LLM provider using Anthropic SDK."""

import logging
import time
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

    # Number of times to retry on 429 / transient errors
    _MAX_RETRIES = 4
    # Initial back-off in seconds; doubles each attempt (1 → 2 → 4 → 8)
    _INITIAL_BACKOFF = 1.0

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

        Automatically retries up to _MAX_RETRIES times on RateLimitError (429)
        or transient 5xx errors with exponential back-off.

        Args:
            messages: Full conversation history in Anthropic format.
            tools: List of tool definitions (Anthropic tool schema format).
            system: System prompt.
            max_tokens: Max tokens for this call.

        Returns:
            anthropic.types.Message — caller inspects .content for tool_use blocks.
        """
        delay = self._INITIAL_BACKOFF
        last_err: Exception = RuntimeError("Unknown error")

        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                return self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    system=system or "You are a helpful assistant.",
                    tools=tools,
                    messages=messages,
                )

            except RateLimitError as e:
                last_err = e
                if attempt < self._MAX_RETRIES:
                    logger.warning(
                        f"Rate limit hit (attempt {attempt}/{self._MAX_RETRIES}). "
                        f"Retrying in {delay:.1f}s…"
                    )
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise RuntimeError(
                        f"Anthropic API rate limit exceeded after {self._MAX_RETRIES} attempts: {e}"
                    ) from e

            except APIStatusError as e:
                # Retry on 5xx (server-side transient errors) only
                if e.status_code >= 500 and attempt < self._MAX_RETRIES:
                    last_err = e
                    logger.warning(
                        f"Anthropic 5xx error {e.status_code} (attempt {attempt}/{self._MAX_RETRIES}). "
                        f"Retrying in {delay:.1f}s…"
                    )
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise RuntimeError(
                        f"Anthropic API error ({e.status_code}): {e.message}"
                    ) from e

            except APIConnectionError as e:
                raise RuntimeError(f"Anthropic API connection failed: {e}") from e

            except Exception as e:
                raise RuntimeError(f"Tool-use call failed: {e}") from e

        raise RuntimeError(f"call_with_tools failed after retries: {last_err}") from last_err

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
