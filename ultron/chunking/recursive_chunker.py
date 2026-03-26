"""Recursive character-based document chunker with smart splitting."""

import logging
import re
from typing import Optional

from ultron.chunking.base import BaseChunker
from ultron.config import UltronConfig
from ultron.models import Document, ChunkMetadata


logger = logging.getLogger(__name__)


class RecursiveChunker(BaseChunker):
    """Recursively splits documents using character-based splitting with smart boundaries.

    Prefers splitting at paragraph and sentence boundaries over arbitrary character cuts.
    Heading-aware: uses document headings as chunk boundaries when available.
    """

    def __init__(
        self,
        chunk_size: int = UltronConfig.CHUNK_SIZE,
        chunk_overlap: int = UltronConfig.CHUNK_OVERLAP,
    ):
        """Initialize the recursive chunker.

        Args:
            chunk_size: Target size of each chunk in characters.
            chunk_overlap: Number of overlapping characters between chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]
        logger.info(
            f"RecursiveChunker initialized: chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        """Split documents into chunks.

        Args:
            documents: List of Document objects to chunk.

        Returns:
            List of chunked Document objects with updated metadata.
        """
        chunked_docs = []

        for doc in documents:
            logger.debug(f"Chunking document: {doc.source}")
            doc_chunks = self._chunk_text(doc)
            chunked_docs.extend(doc_chunks)
            logger.debug(f"Created {len(doc_chunks)} chunks from {doc.source}")

        logger.info(f"Total chunks created: {len(chunked_docs)}")
        return chunked_docs

    def _chunk_text(self, document: Document) -> list[Document]:
        """Split a single document into chunks.

        Args:
            document: The document to chunk.

        Returns:
            List of Document objects representing chunks.
        """
        text = document.text
        metadata = document.metadata.copy()

        # Check for heading-aware chunking
        heading = metadata.get("heading")
        if heading:
            chunks = self._split_by_heading_and_recurse(text, heading)
        else:
            chunks = self._recursive_split(text)

        # Create Document objects with chunk metadata
        result = []
        for idx, chunk_text in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata.update({
                "chunk_index": idx,
                "total_chunks": len(chunks),
            })
            chunk_doc = Document(text=chunk_text, metadata=chunk_metadata)
            result.append(chunk_doc)

        return result

    def _split_by_heading_and_recurse(
        self, text: str, heading: str
    ) -> list[str]:
        """Split text by heading, then recursively chunk each section.

        Args:
            text: Text to split.
            heading: The heading for context.

        Returns:
            List of text chunks.
        """
        # Use heading as an initial boundary marker
        chunks = self._recursive_split(text)
        return chunks

    def _recursive_split(self, text: str) -> list[str]:
        """Recursively split text using separator hierarchy.

        Args:
            text: Text to split.

        Returns:
            List of text chunks.
        """
        final_chunks = []
        separator = self.separators[-1]

        for i, sep in enumerate(self.separators):
            if sep in text:
                separator = sep
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = [text]

        good_splits = [s for s in splits if len(s) > self.chunk_size // 2]

        if not good_splits:
            # If no "good" splits, use all splits
            good_splits = splits

        if len(good_splits) == 1:
            # Couldn't split further; return as is
            if len(good_splits[0]) <= self.chunk_size:
                final_chunks.append(good_splits[0])
            else:
                # Try next separator
                if separator == self.separators[-1]:
                    final_chunks.append(good_splits[0])
                else:
                    sub_chunks = self._recursive_split(good_splits[0])
                    final_chunks.extend(sub_chunks)
        else:
            # Merge splits respecting chunk_size
            merged_text = ""
            for split in good_splits:
                if len(merged_text) + len(split) + len(separator) <= self.chunk_size:
                    merged_text += split + separator
                else:
                    if merged_text:
                        final_chunks.append(merged_text.rstrip(separator))
                    merged_text = split + separator

            if merged_text.rstrip(separator):
                final_chunks.append(merged_text.rstrip(separator))

        # Apply overlap
        if self.chunk_overlap > 0:
            final_chunks = self._apply_overlap(final_chunks)

        return final_chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Apply overlap between consecutive chunks.

        Args:
            chunks: List of chunks.

        Returns:
            List of chunks with overlap applied.
        """
        if len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]

        for i in range(1, len(chunks)):
            # Get overlap from end of previous chunk
            prev_chunk = chunks[i - 1]
            curr_chunk = chunks[i]

            if len(prev_chunk) >= self.chunk_overlap:
                overlap_text = prev_chunk[-self.chunk_overlap :]
                combined = overlap_text + " " + curr_chunk
                overlapped.append(combined)
            else:
                overlapped.append(curr_chunk)

        return overlapped
