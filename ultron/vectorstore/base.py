"""Base class for vector store implementations."""

from abc import ABC, abstractmethod

from ultron.models import Document, SearchResult


class VectorStore(ABC):
    """Abstract base class for vector store implementations."""

    @abstractmethod
    def add_documents(
        self, documents: list[Document], collection: str = "default"
    ) -> None:
        """Add documents to the vector store.

        Args:
            documents: List of Document objects to add.
            collection: Name of the collection to add documents to.

        Raises:
            Exception: If documents cannot be added.
        """
        pass

    @abstractmethod
    def query(
        self, query_text: str, collection: str = "default", top_k: int = 5
    ) -> list[SearchResult]:
        """Query the vector store for similar documents.

        Args:
            query_text: Text to search for.
            collection: Name of the collection to search in.
            top_k: Number of top results to return.

        Returns:
            List of SearchResult objects sorted by relevance.

        Raises:
            Exception: If query fails.
        """
        pass

    @abstractmethod
    def delete_collection(self, collection: str) -> None:
        """Delete an entire collection from the vector store.

        Args:
            collection: Name of the collection to delete.

        Raises:
            Exception: If collection cannot be deleted.
        """
        pass

    @abstractmethod
    def list_collections(self) -> list[str]:
        """List all available collections.

        Returns:
            List of collection names.
        """
        pass

    @abstractmethod
    def collection_stats(self, collection: str) -> dict:
        """Get statistics about a collection.

        Args:
            collection: Name of the collection.

        Returns:
            Dictionary with collection statistics (doc_count, etc.).
        """
        pass
