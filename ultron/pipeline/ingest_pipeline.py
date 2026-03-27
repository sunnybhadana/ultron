"""Ingest pipeline for processing and storing documents."""

import logging
from pathlib import Path
from typing import Optional

from ultron.models import Document
from ultron.config import UltronConfig
from ultron.ingestors import IngestorRegistry
from ultron.chunking.base import BaseChunker
from ultron.embeddings import LocalEmbedder

logger = logging.getLogger(__name__)


class IngestPipeline:
    """Orchestrates the document ingestion workflow.

    Pipeline steps:
    1. Accept source (file path or URL)
    2. Use IngestorRegistry to find the right ingestor
    3. Extract text → get list[Document]
    4. Chunk documents using chunker
    5. Embed and store chunks in vector store
    6. Return ingestion stats
    """

    def __init__(self, chunker: Optional[BaseChunker] = None, vector_store=None):
        """Initialize the ingest pipeline.

        Args:
            chunker: Document chunker instance. Auto-initialized if None.
            vector_store: Vector store instance. Auto-initialized if None.
        """
        self.chunker = chunker
        self.vector_store = vector_store
        self.embedder = LocalEmbedder()

        if self.chunker is None:
            self._init_chunker()

        if self.vector_store is None:
            self._init_vector_store()

        logger.info("IngestPipeline initialized")

    def _init_chunker(self):
        """Initialize the default chunker based on config."""
        try:
            from ultron.chunking.recursive_chunker import RecursiveChunker
            self.chunker = RecursiveChunker(
                chunk_size=UltronConfig.CHUNK_SIZE,
                chunk_overlap=UltronConfig.CHUNK_OVERLAP,
            )
            logger.info("Initialized RecursiveChunker")
        except Exception as e:
            logger.warning(f"Failed to initialize chunker: {e}")
            # Minimal fallback chunker
            from ultron.chunking.base import BaseChunker
            from ultron.models import Document

            class _PassthroughChunker(BaseChunker):
                def chunk(self, documents):
                    return documents

            self.chunker = _PassthroughChunker()

    def _init_vector_store(self):
        """Initialize vector store based on config."""
        try:
            from ultron.vectorstore import ChromaVectorStore

            self.vector_store = ChromaVectorStore(
                persist_dir=UltronConfig.CHROMA_PERSIST_DIR
            )
            logger.info("Initialized ChromaVectorStore")
        except Exception as e:
            logger.warning(f"Failed to initialize vector store: {e}")
            self.vector_store = None

    def ingest(self, source: str, collection: str = "default") -> dict:
        """Ingest a single source (file or URL).

        Args:
            source: File path or URL to ingest.
            collection: Vector store collection name.

        Returns:
            Dictionary with ingestion stats:
            {
                "source": str,
                "num_docs": int,
                "num_chunks": int,
                "collection": str,
                "status": "success" or "error",
                "error": Optional[str]
            }
        """
        try:
            logger.info(f"Starting ingestion: {source}")

            # Step 1: Find appropriate ingestor
            ingestor = IngestorRegistry.get_ingestor(source)
            logger.debug(f"Using ingestor: {ingestor.__class__.__name__}")

            # Step 2: Extract text
            documents = ingestor.extract_text(source)
            num_docs = len(documents)
            logger.info(f"Extracted {num_docs} document(s) from {source}")

            if not documents:
                return {
                    "source": source,
                    "num_docs": 0,
                    "num_chunks": 0,
                    "collection": collection,
                    "status": "error",
                    "error": "No text extracted from source",
                }

            # Step 3: Chunk documents
            chunks = self.chunker.chunk(documents)
            num_chunks = len(chunks)
            logger.info(f"Created {num_chunks} chunk(s) from {num_docs} document(s)")

            # Step 4: Embed and store
            if self.vector_store:
                texts = [chunk.text for chunk in chunks]
                embeddings = self.embedder.embed(texts)

                for chunk, embedding in zip(chunks, embeddings):
                    self.vector_store.add_document(
                        text=chunk.text,
                        metadata=chunk.metadata,
                        embedding=embedding,
                        collection=collection,
                    )

                logger.info(
                    f"Stored {num_chunks} chunks in collection '{collection}'"
                )

            return {
                "source": source,
                "num_docs": num_docs,
                "num_chunks": num_chunks,
                "collection": collection,
                "status": "success",
            }

        except Exception as e:
            error_msg = f"Ingestion failed for {source}: {e}"
            logger.error(error_msg)
            return {
                "source": source,
                "num_docs": 0,
                "num_chunks": 0,
                "collection": collection,
                "status": "error",
                "error": str(e),
            }

    def ingest_directory(
        self,
        path: str,
        collection: str = "default",
        recursive: bool = True,
    ) -> dict:
        """Ingest all files in a directory.

        Args:
            path: Directory path to ingest.
            collection: Vector store collection name.
            recursive: If True, recursively ingest subdirectories.

        Returns:
            Dictionary with aggregated ingestion stats:
            {
                "directory": str,
                "total_docs": int,
                "total_chunks": int,
                "files_processed": int,
                "files_failed": int,
                "collection": str,
                "results": list[dict]  # Individual file results
            }
        """
        try:
            dir_path = Path(path)
            if not dir_path.is_dir():
                raise ValueError(f"Not a directory: {path}")

            logger.info(f"Starting directory ingestion: {path} (recursive={recursive})")

            # Find all files
            if recursive:
                files = list(dir_path.rglob("*"))
            else:
                files = list(dir_path.glob("*"))

            # Filter to regular files only
            files = [f for f in files if f.is_file()]
            logger.info(f"Found {len(files)} file(s) to process")

            results = []
            total_docs = 0
            total_chunks = 0
            files_failed = 0

            for file_path in files:
                result = self.ingest(str(file_path), collection=collection)
                results.append(result)

                if result["status"] == "success":
                    total_docs += result["num_docs"]
                    total_chunks += result["num_chunks"]
                else:
                    files_failed += 1

            files_processed = len(results) - files_failed

            return {
                "directory": path,
                "total_docs": total_docs,
                "total_chunks": total_chunks,
                "files_processed": files_processed,
                "files_failed": files_failed,
                "collection": collection,
                "results": results,
            }

        except Exception as e:
            error_msg = f"Directory ingestion failed for {path}: {e}"
            logger.error(error_msg)
            return {
                "directory": path,
                "total_docs": 0,
                "total_chunks": 0,
                "files_processed": 0,
                "files_failed": 0,
                "collection": collection,
                "error": str(e),
                "results": [],
            }

    def reingest(self, source: str, collection: str = "default") -> dict:
        """Clear old data for a source and re-process it.

        Args:
            source: Source to reingest.
            collection: Vector store collection name.

        Returns:
            Ingestion stats (same as ingest method).
        """
        try:
            logger.info(f"Starting reingestion: {source}")

            # Clear old data from vector store
            if self.vector_store:
                self.vector_store.delete_by_source(source, collection=collection)
                logger.info(f"Cleared old chunks for {source}")

            # Re-ingest
            return self.ingest(source, collection=collection)

        except Exception as e:
            error_msg = f"Reingestion failed for {source}: {e}"
            logger.error(error_msg)
            return {
                "source": source,
                "num_docs": 0,
                "num_chunks": 0,
                "collection": collection,
                "status": "error",
                "error": str(e),
            }
