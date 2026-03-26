"""Chromadb-based vector store implementation."""

import logging
from typing import Optional
import uuid

from ultron.vectorstore.base import VectorStore
from ultron.embeddings import LocalEmbedder
from ultron.config import UltronConfig
from ultron.models import Document, SearchResult


logger = logging.getLogger(__name__)


class ChromaVectorStore(VectorStore):
    """Vector store backed by Chromadb with persistent storage.

    Uses LocalEmbedder for generating embeddings and chromadb for storage
    and similarity search.
    """

    def __init__(
        self,
        persist_dir: str = UltronConfig.CHROMA_PERSIST_DIR,
        embedder: Optional[LocalEmbedder] = None,
    ):
        """Initialize the Chroma vector store.

        Args:
            persist_dir: Directory for persistent storage.
            embedder: Optional custom Embedder instance. Defaults to LocalEmbedder.

        Raises:
            ImportError: If chromadb is not installed.
        """
        try:
            import chromadb
            from chromadb.config import Settings

            self.chromadb = chromadb
            self.Settings = Settings
        except ImportError:
            logger.error(
                "chromadb not installed. Install it with: pip install chromadb"
            )
            raise

        self.persist_dir = persist_dir
        self.embedder = embedder or LocalEmbedder()

        logger.info(f"Initializing ChromaVectorStore with persist_dir: {persist_dir}")

        try:
            settings = self.Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=persist_dir,
                anonymized_telemetry=False,
            )
            self.client = self.chromadb.Client(settings)
            logger.info("ChromaVectorStore initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaVectorStore: {e}")
            raise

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
        if not documents:
            logger.warning("Empty document list provided to add_documents()")
            return

        logger.info(
            f"Adding {len(documents)} documents to collection '{collection}'"
        )

        try:
            # Get or create collection
            chroma_collection = self.client.get_or_create_collection(
                name=collection,
                metadata={"hnsw:space": "cosine"},
            )

            # Prepare texts and metadata
            texts = [doc.text for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            ids = [
                f"{doc.metadata.get('source', 'unknown')}_{uuid.uuid4().hex[:8]}"
                for doc in documents
            ]

            # Embed texts
            logger.debug(f"Embedding {len(texts)} texts")
            embeddings = self.embedder.embed(texts)

            # Add to collection
            chroma_collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=texts,
            )

            logger.info(
                f"Successfully added {len(documents)} documents to '{collection}'"
            )

        except Exception as e:
            logger.error(f"Failed to add documents to collection '{collection}': {e}")
            raise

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
            Exception: If query fails or collection doesn't exist.
        """
        logger.debug(f"Querying collection '{collection}' with top_k={top_k}")

        try:
            # Check if collection exists
            collections = self.client.list_collections()
            collection_names = [c.name for c in collections]

            if collection not in collection_names:
                logger.warning(f"Collection '{collection}' does not exist")
                return []

            chroma_collection = self.client.get_collection(name=collection)

            # Embed query
            logger.debug("Embedding query text")
            query_embedding = self.embedder.embed([query_text])[0]

            # Query
            results = chroma_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["embeddings", "documents", "metadatas", "distances"],
            )

            # Convert to SearchResult objects
            search_results = []
            if results and results["documents"] and len(results["documents"]) > 0:
                for i, doc_text in enumerate(results["documents"][0]):
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    # Chroma returns distances, convert to similarity score (0-1)
                    distance = results["distances"][0][i] if results["distances"] else 0
                    score = 1 - (distance / 2)  # Convert cosine distance to similarity
                    score = max(0, min(1, score))  # Clamp to [0, 1]

                    result = SearchResult(
                        text=doc_text,
                        metadata=metadata,
                        score=score,
                        document_id=results["ids"][0][i]
                        if results.get("ids") and results["ids"][0]
                        else None,
                    )
                    search_results.append(result)

            logger.debug(f"Query returned {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Failed to query collection '{collection}': {e}")
            raise

    def delete_collection(self, collection: str) -> None:
        """Delete an entire collection from the vector store.

        Args:
            collection: Name of the collection to delete.

        Raises:
            Exception: If collection cannot be deleted.
        """
        logger.info(f"Deleting collection '{collection}'")

        try:
            self.client.delete_collection(name=collection)
            logger.info(f"Successfully deleted collection '{collection}'")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection}': {e}")
            raise

    def list_collections(self) -> list[str]:
        """List all available collections.

        Returns:
            List of collection names.
        """
        try:
            collections = self.client.list_collections()
            collection_names = [c.name for c in collections]
            logger.debug(f"Found {len(collection_names)} collections")
            return collection_names
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []

    def collection_stats(self, collection: str) -> dict:
        """Get statistics about a collection.

        Args:
            collection: Name of the collection.

        Returns:
            Dictionary with collection statistics.
        """
        logger.debug(f"Fetching stats for collection '{collection}'")

        try:
            collections = self.client.list_collections()
            collection_names = [c.name for c in collections]

            if collection not in collection_names:
                logger.warning(f"Collection '{collection}' does not exist")
                return {
                    "exists": False,
                    "doc_count": 0,
                    "error": "Collection not found",
                }

            chroma_collection = self.client.get_collection(name=collection)
            doc_count = chroma_collection.count()

            stats = {
                "exists": True,
                "doc_count": doc_count,
                "collection_name": collection,
            }

            logger.debug(f"Collection stats: {stats}")
            return stats

        except Exception as e:
            logger.error(f"Failed to get stats for collection '{collection}': {e}")
            return {
                "exists": False,
                "doc_count": 0,
                "error": str(e),
            }
