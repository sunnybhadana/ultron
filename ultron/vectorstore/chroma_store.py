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
    """Vector store backed by ChromaDB with persistent storage.

    Uses LocalEmbedder for generating embeddings and ChromaDB for storage
    and similarity search. Compatible with ChromaDB >= 0.4.x (new client API).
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
            Exception: If ChromaDB client cannot be created.
        """
        try:
            import chromadb
            self.chromadb = chromadb
        except ImportError:
            logger.error("chromadb not installed. Run: pip install chromadb")
            raise

        self.persist_dir = persist_dir
        self.embedder = embedder or LocalEmbedder()

        logger.info(f"Initializing ChromaVectorStore with persist_dir: {persist_dir}")

        # Use the new PersistentClient API (ChromaDB >= 0.4.x)
        self.client = chromadb.PersistentClient(path=persist_dir)
        logger.info("ChromaVectorStore initialized successfully")

    # ── Write ──────────────────────────────────────────────────────────────

    def add_documents(
        self, documents: list[Document], collection: str = "default"
    ) -> None:
        """Embed and store a batch of Document objects.

        Args:
            documents: List of Document objects to add.
            collection: Collection name.
        """
        if not documents:
            logger.warning("Empty document list provided to add_documents()")
            return

        logger.info(f"Adding {len(documents)} documents to collection '{collection}'")

        chroma_col = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )

        texts = [doc.text for doc in documents]
        metadatas = []
        for doc in documents:
            # ChromaDB requires all metadata values to be str/int/float/bool
            clean = {}
            for k, v in doc.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean[k] = v
                else:
                    clean[k] = str(v)
            metadatas.append(clean)

        ids = [
            f"{doc.metadata.get('source', 'unknown')}_{uuid.uuid4().hex[:8]}"
            for doc in documents
        ]

        embeddings = self.embedder.embed(texts)

        chroma_col.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=texts,
        )

        logger.info(f"Successfully added {len(documents)} documents to '{collection}'")

    def add_document(
        self,
        text: str,
        metadata: dict,
        embedding: list[float],
        collection: str = "default",
    ) -> None:
        """Store a single pre-embedded chunk.

        This is the method called by IngestPipeline when it embeds chunks
        itself before storing. Wraps add_documents() for convenience.

        Args:
            text: Chunk text content.
            metadata: Chunk metadata dict.
            embedding: Pre-computed embedding vector.
            collection: Collection name.
        """
        chroma_col = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )

        doc_id = f"{metadata.get('source', 'unknown')}_{uuid.uuid4().hex[:8]}"

        # Sanitise metadata — ChromaDB only accepts str/int/float/bool values
        clean_meta = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                clean_meta[k] = v
            else:
                clean_meta[k] = str(v)

        chroma_col.add(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[clean_meta],
            documents=[text],
        )

    # ── Read ───────────────────────────────────────────────────────────────

    def query(
        self, query_text: str, collection: str = "default", top_k: int = 5
    ) -> list[SearchResult]:
        """Semantic search — return top_k most relevant chunks.

        Args:
            query_text: Natural language query.
            collection: Collection to search.
            top_k: Number of results to return.

        Returns:
            List of SearchResult objects sorted by relevance score (high = relevant).
        """
        logger.debug(f"Querying collection '{collection}' with top_k={top_k}")

        try:
            collections = [c.name for c in self.client.list_collections()]
            if collection not in collections:
                logger.warning(f"Collection '{collection}' does not exist")
                return []

            chroma_col = self.client.get_collection(name=collection)

            query_embedding = self.embedder.embed([query_text])[0]

            results = chroma_col.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, chroma_col.count()),
                include=["documents", "metadatas", "distances"],
            )

            search_results = []
            if results and results.get("documents") and results["documents"]:
                for i, doc_text in enumerate(results["documents"][0]):
                    metadata = results["metadatas"][0][i] if results.get("metadatas") else {}
                    distance = results["distances"][0][i] if results.get("distances") else 0.0
                    # ChromaDB cosine distance is in [0, 2]; convert to similarity [0, 1]
                    score = max(0.0, min(1.0, 1.0 - distance / 2.0))

                    search_results.append(SearchResult(
                        text=doc_text,
                        metadata=metadata,
                        score=score,
                        document_id=results["ids"][0][i] if results.get("ids") else None,
                    ))

            logger.debug(f"Query returned {len(search_results)} results")
            return search_results

        except Exception as e:
            logger.error(f"Failed to query collection '{collection}': {e}")
            raise

    # ── Delete ─────────────────────────────────────────────────────────────

    def delete_collection(self, collection: str) -> None:
        """Delete an entire collection."""
        logger.info(f"Deleting collection '{collection}'")
        try:
            self.client.delete_collection(name=collection)
            logger.info(f"Successfully deleted collection '{collection}'")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection}': {e}")
            raise

    def delete_by_source(self, source: str, collection: str = "default") -> int:
        """Delete all chunks whose metadata['source'] matches the given value.

        Used by reingest() to clear old data before re-processing a source.

        Args:
            source: The source identifier to match.
            collection: Collection to delete from.

        Returns:
            Number of chunks deleted.
        """
        try:
            collections = [c.name for c in self.client.list_collections()]
            if collection not in collections:
                return 0

            chroma_col = self.client.get_collection(name=collection)

            # Fetch all IDs where source matches
            results = chroma_col.get(
                where={"source": source},
                include=[],  # only need IDs
            )

            ids_to_delete = results.get("ids", [])
            if ids_to_delete:
                chroma_col.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} chunks for source '{source}'")
            return len(ids_to_delete)

        except Exception as e:
            logger.warning(f"delete_by_source failed for '{source}': {e}")
            return 0

    # ── Metadata ───────────────────────────────────────────────────────────

    def list_collections(self) -> list[str]:
        """List all collection names."""
        try:
            return [c.name for c in self.client.list_collections()]
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []

    def collection_stats(self, collection: str) -> dict:
        """Get statistics about a collection.

        Returns a dict with at minimum:
            count (int): number of stored chunks
            exists (bool): whether the collection exists
        """
        try:
            collections = [c.name for c in self.client.list_collections()]
            if collection not in collections:
                return {"exists": False, "count": 0}

            chroma_col = self.client.get_collection(name=collection)
            n = chroma_col.count()
            return {"exists": True, "count": n, "collection": collection}

        except Exception as e:
            logger.error(f"Failed to get stats for collection '{collection}': {e}")
            return {"exists": False, "count": 0, "error": str(e)}
