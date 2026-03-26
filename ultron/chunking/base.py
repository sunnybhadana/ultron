"""Base class for document chunking."""

from abc import ABC, abstractmethod
from ultron.models import Document


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""

    @abstractmethod
    def chunk(self, documents: list[Document]) -> list[Document]:
        """Split documents into smaller chunks.

        Args:
            documents: List of Document objects to chunk.

        Returns:
            List of chunked Document objects with metadata.
        """
        pass
