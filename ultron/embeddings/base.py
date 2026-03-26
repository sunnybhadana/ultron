"""Base class for embedding providers."""

from abc import ABC, abstractmethod


class Embedder(ABC):
    """Abstract base class for text embedding providers."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts into vector space.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (list of floats for each text).
        """
        pass
