"""Feedback manager — processes user feedback and triggers learning.

Single Responsibility: Receives feedback, stores it, and delegates learning.
Interface Segregation: Exposes only feedback-related methods.
"""

import logging
from typing import Optional

from ultron.models import Feedback, FeedbackType
from ultron.memory.memory_store import MemoryStore

logger = logging.getLogger(__name__)


class FeedbackManager:
    """Processes user feedback on Ultron's responses.

    Coordinates between the MemoryStore (storage) and PatternLearner
    (analysis). Tracks interaction history for a session to enable
    the 'good' / 'bad' feedback flow.
    """

    def __init__(self, memory_store: MemoryStore):
        self._memory = memory_store
        self._last_interaction: Optional[dict] = None
        logger.info("FeedbackManager initialized")

    def record_interaction(self, query: str, response: str, domain: Optional[str] = None):
        """Record the latest interaction so feedback can reference it.

        Args:
            query: The user's query.
            response: Ultron's response.
            domain: Detected domain of the interaction.
        """
        self._last_interaction = {
            "query": query,
            "response": response,
            "domain": domain,
        }

    def submit_positive(self, tags: Optional[list[str]] = None) -> str:
        """Mark the last response as good.

        Args:
            tags: Optional tags for categorization.

        Returns:
            Feedback ID.

        Raises:
            ValueError: If no prior interaction to give feedback on.
        """
        if not self._last_interaction:
            raise ValueError("No prior interaction to give feedback on.")

        feedback = Feedback(
            feedback_type=FeedbackType.POSITIVE,
            query=self._last_interaction["query"],
            original_response=self._last_interaction["response"],
            domain=self._last_interaction.get("domain"),
            tags=tags or [],
        )
        feedback_id = self._memory.store_feedback(feedback)
        logger.info(f"Positive feedback recorded: {feedback_id}")
        return feedback_id

    def submit_negative(
        self, reason: Optional[str] = None, tags: Optional[list[str]] = None
    ) -> str:
        """Mark the last response as bad.

        Args:
            reason: Why the response was bad.
            tags: Optional tags.

        Returns:
            Feedback ID.

        Raises:
            ValueError: If no prior interaction to give feedback on.
        """
        if not self._last_interaction:
            raise ValueError("No prior interaction to give feedback on.")

        feedback = Feedback(
            feedback_type=FeedbackType.NEGATIVE,
            query=self._last_interaction["query"],
            original_response=self._last_interaction["response"],
            correction=reason,
            domain=self._last_interaction.get("domain"),
            tags=tags or [],
        )
        feedback_id = self._memory.store_feedback(feedback)
        logger.info(f"Negative feedback recorded: {feedback_id}")
        return feedback_id

    def submit_correction(
        self, correction: str, tags: Optional[list[str]] = None
    ) -> str:
        """Provide a correction for the last response.

        This is the most valuable feedback type — it teaches Ultron
        the right answer for this specific scenario.

        Args:
            correction: The correct response/approach.
            tags: Optional tags.

        Returns:
            Feedback ID.

        Raises:
            ValueError: If no prior interaction to give feedback on.
        """
        if not self._last_interaction:
            raise ValueError("No prior interaction to give feedback on.")

        feedback = Feedback(
            feedback_type=FeedbackType.CORRECTION,
            query=self._last_interaction["query"],
            original_response=self._last_interaction["response"],
            correction=correction,
            domain=self._last_interaction.get("domain"),
            tags=tags or [],
        )
        feedback_id = self._memory.store_feedback(feedback)
        logger.info(f"Correction feedback recorded: {feedback_id}")
        return feedback_id

    def submit_feedback_for_query(
        self,
        query: str,
        response: str,
        feedback_type: str,
        correction: Optional[str] = None,
        domain: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> str:
        """Submit feedback for a specific query/response pair.

        Standalone method that doesn't rely on session tracking.

        Args:
            query: The original query.
            response: The response given.
            feedback_type: One of 'positive', 'negative', 'correction'.
            correction: The correct answer (required for 'correction' type).
            domain: Domain classification.
            tags: Optional tags.

        Returns:
            Feedback ID.
        """
        feedback = Feedback(
            feedback_type=feedback_type,
            query=query,
            original_response=response,
            correction=correction,
            domain=domain,
            tags=tags or [],
        )
        return self._memory.store_feedback(feedback)

    @property
    def has_pending_interaction(self) -> bool:
        """Check if there's an interaction awaiting feedback."""
        return self._last_interaction is not None
