"""Ollama LLM provider using httpx."""

import logging
import httpx
from typing import Optional

from ultron.llm.base import LLMProvider
from ultron.config import UltronConfig

logger = logging.getLogger(__name__)


class OllamaLLM(LLMProvider):
    """LLM provider using Ollama (local LLM)."""

    def __init__(
        self,
        host: Optional[str] = None,
        model: Optional[str] = None,
        streaming: bool = False,
    ):
        """Initialize Ollama LLM.

        Args:
            host: Ollama server URL. Defaults to config value.
            model: Model name. Defaults to config value.
            streaming: Whether to use streaming response.
        """
        self.host = host or UltronConfig.OLLAMA_HOST
        self.model = model or UltronConfig.OLLAMA_MODEL
        self.streaming = streaming

        # Ensure host doesn't have trailing slash
        self.host = self.host.rstrip("/")

        logger.info(f"Initialized OllamaLLM with model: {self.model} at {self.host}")

    def generate(self, prompt: str, system: str = None) -> str:
        """Generate text using Ollama.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If the API call fails.
        """
        try:
            logger.debug(f"Generating with Ollama (model={self.model})")

            url = f"{self.host}/api/generate"

            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": self.streaming,
            }

            if system:
                payload["system"] = system

            # Ollama can be slow on first call (model loading into memory)
            # and for long context prompts (RAG with many chunks).
            # Use generous timeouts: 120s connect, 300s read.
            timeout = httpx.Timeout(connect=120.0, read=300.0, write=30.0, pool=30.0)
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()

            if self.streaming:
                # For streaming responses, concatenate all chunks
                full_response = ""
                for line in response.iter_lines():
                    if line:
                        import json
                        chunk = json.loads(line)
                        if "response" in chunk:
                            full_response += chunk["response"]
                            if chunk.get("done", False):
                                break
                response_text = full_response
            else:
                # For non-streaming responses
                import json
                data = json.loads(response.text)
                response_text = data.get("response", "")

            logger.debug(f"Ollama response received ({len(response_text)} chars)")

            return response_text

        except httpx.ConnectError as e:
            error_msg = f"Failed to connect to Ollama at {self.host}: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                error_msg = (
                    f"Model '{self.model}' not found on Ollama at {self.host}. "
                    "Make sure the model is pulled and available."
                )
            else:
                error_msg = f"Ollama API error (status {e.response.status_code}): {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        except Exception as e:
            error_msg = f"Unexpected error during Ollama generation: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e
