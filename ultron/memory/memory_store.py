"""Central memory store — persists feedback, patterns, and learned knowledge.

Single Responsibility: Stores and retrieves memory items from the vector store.
Open/Closed: New memory types can be added without modifying this class.
Dependency Inversion: Depends on VectorStore abstraction, not ChromaDB directly.
"""

import logging
import uuid
from typing import Optional

from ultron.models import Document, SearchResult, Feedback, LearnedPattern
from ultron.config import UltronConfig
from ultron.vectorstore.base import VectorStore

logger = logging.getLogger(__name__)


class MemoryStore:
    """Persistent memory layer backed by a VectorStore.

    Manages three collections:
    - feedback: Stores corrections, positive/negative signals
    - patterns: Stores learned rules and conventions
    - memory: General memory for domain knowledge accumulation
    """

    def __init__(self, vector_store: VectorStore):
        self._store = vector_store
        logger.info("MemoryStore initialized")

    # ── Feedback Storage ───────────────────────────────────────────

    def store_feedback(self, feedback: Feedback) -> str:
        """Store a feedback entry and return its ID.

        Args:
            feedback: The Feedback object to store.

        Returns:
            The generated ID for this feedback entry.
        """
        feedback_id = f"fb_{uuid.uuid4().hex[:12]}"
        doc = Document(
            text=feedback.to_storable_text(),
            metadata={
                "id": feedback_id,
                "type": "feedback",
                "feedback_type": feedback.feedback_type,
                "domain": feedback.domain or "general",
                "query": feedback.query,
                "tags": ",".join(feedback.tags),
                "timestamp": feedback.timestamp,
            },
        )
        self._store.add_documents([doc], collection=UltronConfig.FEEDBACK_COLLECTION)
        logger.info(f"Stored feedback {feedback_id} (type={feedback.feedback_type})")
        return feedback_id

    def retrieve_relevant_feedback(
        self, query: str, domain: Optional[str] = None, top_k: int = 0
    ) -> list[SearchResult]:
        """Retrieve feedback entries relevant to a query.

        Args:
            query: The current user query.
            domain: Optional domain filter.
            top_k: Number of results. Defaults to config.

        Returns:
            Relevant feedback as SearchResult objects.
        """
        k = top_k or UltronConfig.MEMORY_TOP_K
        search_query = query
        if domain:
            search_query = f"[{domain}] {query}"

        results = self._store.query(
            query_text=search_query,
            collection=UltronConfig.FEEDBACK_COLLECTION,
            top_k=k,
        )
        logger.debug(f"Retrieved {len(results)} feedback entries for query")
        return results

    # ── Pattern Storage ────────────────────────────────────────────

    def store_pattern(self, pattern: LearnedPattern) -> str:
        """Store a learned pattern and return its ID.

        Args:
            pattern: The LearnedPattern object to store.

        Returns:
            The generated ID for this pattern.
        """
        pattern_id = f"pt_{uuid.uuid4().hex[:12]}"
        doc = Document(
            text=pattern.to_storable_text(),
            metadata={
                "id": pattern_id,
                "type": "pattern",
                "domain": pattern.domain,
                "confidence": pattern.confidence,
                "times_reinforced": pattern.times_reinforced,
                "timestamp": pattern.timestamp,
            },
        )
        self._store.add_documents([doc], collection=UltronConfig.PATTERNS_COLLECTION)
        logger.info(
            f"Stored pattern {pattern_id} (domain={pattern.domain}, "
            f"confidence={pattern.confidence:.2f})"
        )
        return pattern_id

    def retrieve_patterns(
        self, query: str, domain: Optional[str] = None, top_k: int = 0
    ) -> list[SearchResult]:
        """Retrieve learned patterns relevant to a query.

        Filters by confidence threshold from config.

        Args:
            query: The current user query.
            domain: Optional domain filter.
            top_k: Number of results.

        Returns:
            Relevant patterns above confidence threshold.
        """
        k = top_k or UltronConfig.MEMORY_TOP_K
        search_query = query
        if domain:
            search_query = f"[{domain}] {query}"

        results = self._store.query(
            query_text=search_query,
            collection=UltronConfig.PATTERNS_COLLECTION,
            top_k=k,
        )

        # Filter by confidence threshold
        threshold = UltronConfig.PATTERN_CONFIDENCE_THRESHOLD
        filtered = [
            r for r in results
            if r.metadata.get("confidence", 0) >= threshold
        ]
        logger.debug(
            f"Retrieved {len(filtered)}/{len(results)} patterns above "
            f"threshold {threshold}"
        )
        return filtered

    # ── General Memory ─────────────────────────────────────────────

    def store_memory(self, text: str, domain: str = "general", metadata: dict = None) -> str:
        """Store a general memory entry.

        Args:
            text: The memory text to store.
            domain: Domain classification.
            metadata: Additional metadata.

        Returns:
            The generated memory ID.
        """
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        meta = {
            "id": memory_id,
            "type": "memory",
            "domain": domain,
        }
        if metadata:
            meta.update(metadata)

        doc = Document(text=text, metadata=meta)
        self._store.add_documents([doc], collection=UltronConfig.MEMORY_COLLECTION)
        logger.info(f"Stored memory {memory_id} (domain={domain})")
        return memory_id

    def retrieve_memories(
        self, query: str, domain: Optional[str] = None, top_k: int = 0
    ) -> list[SearchResult]:
        """Retrieve relevant memories.

        Args:
            query: The current query.
            domain: Optional domain filter.
            top_k: Number of results.

        Returns:
            Relevant memory entries.
        """
        k = top_k or UltronConfig.MEMORY_TOP_K
        search_query = query
        if domain:
            search_query = f"[{domain}] {query}"

        return self._store.query(
            query_text=search_query,
            collection=UltronConfig.MEMORY_COLLECTION,
            top_k=k,
        )

    # ── Unified Retrieval ──────────────────────────────────────────

    def retrieve_all_context(
        self, query: str, domain: Optional[str] = None
    ) -> dict[str, list[SearchResult]]:
        """Retrieve feedback, patterns, and memories in one call.

        Args:
            query: The current query.
            domain: Optional domain filter.

        Returns:
            Dict with keys 'feedback', 'patterns', 'memories'.
        """
        return {
            "feedback": self.retrieve_relevant_feedback(query, domain),
            "patterns": self.retrieve_patterns(query, domain),
            "memories": self.retrieve_memories(query, domain),
        }
