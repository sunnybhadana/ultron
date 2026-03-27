"""Pattern learner — extracts and reinforces patterns from feedback.

Single Responsibility: Analyzes feedback to discover recurring patterns.
Open/Closed: Pattern extraction strategies can be extended without modification.
"""

import logging
from typing import Optional

from ultron.models import LearnedPattern, SearchResult, FeedbackType
from ultron.config import UltronConfig
from ultron.memory.memory_store import MemoryStore
from ultron.llm.base import LLMProvider

logger = logging.getLogger(__name__)

PATTERN_EXTRACTION_PROMPT = """Analyze the following feedback entries and extract reusable patterns.

A "pattern" is a rule, convention, or best practice that should be applied in future similar situations.

Feedback entries:
{feedback_text}

Domain: {domain}

Extract 1-3 concise patterns. Each pattern should be:
- Actionable (can be applied to future work)
- Specific to the domain
- Based on the corrections/feedback given

Format each pattern on its own line, starting with "PATTERN:" followed by the pattern description.
If no clear patterns emerge, respond with "NO_PATTERNS".
"""


class PatternLearner:
    """Discovers and manages learned patterns from accumulated feedback.

    Uses an LLM to analyze clusters of feedback and extract reusable
    rules. Reinforces existing patterns when new evidence supports them,
    and decays patterns that get contradicted.
    """

    def __init__(self, memory_store: MemoryStore, llm: Optional[LLMProvider] = None):
        self._memory = memory_store
        self._llm = llm
        logger.info("PatternLearner initialized")

    def set_llm(self, llm: LLMProvider):
        """Set the LLM provider (allows deferred initialization).

        Args:
            llm: LLM provider to use for pattern extraction.
        """
        self._llm = llm

    def learn_from_feedback(self, domain: str, query_context: str = "") -> list[str]:
        """Analyze recent feedback for a domain and extract new patterns.

        Args:
            domain: The domain to analyze (e.g., 'java', 'spring-boot').
            query_context: Optional context to focus the analysis.

        Returns:
            List of pattern IDs that were created or reinforced.
        """
        if not self._llm:
            logger.warning("No LLM available for pattern learning")
            return []

        # Retrieve recent feedback for this domain
        feedback_results = self._memory.retrieve_relevant_feedback(
            query=query_context or domain,
            domain=domain,
            top_k=10,
        )

        if len(feedback_results) < 2:
            logger.debug(f"Not enough feedback for domain '{domain}' to learn patterns")
            return []

        # Build feedback text for the LLM
        feedback_text = "\n\n".join(
            f"- {r.text}" for r in feedback_results
        )

        # Ask LLM to extract patterns
        prompt = PATTERN_EXTRACTION_PROMPT.format(
            feedback_text=feedback_text,
            domain=domain,
        )

        try:
            response = self._llm.generate(prompt=prompt)
        except Exception as e:
            logger.error(f"LLM pattern extraction failed: {e}")
            return []

        if "NO_PATTERNS" in response:
            logger.debug(f"No patterns found for domain '{domain}'")
            return []

        # Parse patterns from LLM response
        pattern_ids = []
        for line in response.strip().split("\n"):
            line = line.strip()
            if line.startswith("PATTERN:"):
                pattern_text = line[len("PATTERN:"):].strip()
                if pattern_text:
                    pattern_id = self._store_or_reinforce(pattern_text, domain)
                    if pattern_id:
                        pattern_ids.append(pattern_id)

        logger.info(f"Learned {len(pattern_ids)} patterns for domain '{domain}'")
        return pattern_ids

    def _store_or_reinforce(self, pattern_text: str, domain: str) -> Optional[str]:
        """Store a new pattern or reinforce an existing similar one.

        Args:
            pattern_text: The pattern description.
            domain: The domain this pattern belongs to.

        Returns:
            The pattern ID (new or existing).
        """
        # Check if a similar pattern already exists
        existing = self._memory.retrieve_patterns(
            query=pattern_text, domain=domain, top_k=3
        )

        for result in existing:
            if result.score > 0.85:
                # Very similar pattern exists — reinforce it
                logger.debug(f"Reinforcing existing pattern (score={result.score:.2f})")
                self._reinforce_pattern(result)
                return result.metadata.get("id")

        # New pattern — store it
        pattern = LearnedPattern(
            pattern=pattern_text,
            domain=domain,
            confidence=0.5,
        )
        return self._memory.store_pattern(pattern)

    def _reinforce_pattern(self, result: SearchResult):
        """Reinforce an existing pattern by increasing its confidence.

        Note: Since ChromaDB doesn't support in-place updates easily,
        we store a new version. The retrieval naturally prefers higher
        confidence entries.

        Args:
            result: The existing pattern search result.
        """
        current_confidence = result.metadata.get("confidence", 0.5)
        times_reinforced = result.metadata.get("times_reinforced", 1)

        new_confidence = min(
            1.0, current_confidence + UltronConfig.PATTERN_REINFORCE_AMOUNT
        )

        pattern = LearnedPattern(
            pattern=result.text,
            domain=result.metadata.get("domain", "general"),
            confidence=new_confidence,
            times_reinforced=times_reinforced + 1,
        )
        self._memory.store_pattern(pattern)
        logger.info(
            f"Pattern reinforced: confidence {current_confidence:.2f} → "
            f"{new_confidence:.2f} (reinforced {times_reinforced + 1} times)"
        )

    def get_domain_expertise_level(self, domain: str) -> dict:
        """Assess expertise level for a domain based on patterns and feedback.

        Args:
            domain: The domain to assess.

        Returns:
            Dict with expertise metrics.
        """
        patterns = self._memory.retrieve_patterns(query=domain, domain=domain, top_k=20)
        feedback = self._memory.retrieve_relevant_feedback(query=domain, domain=domain, top_k=20)

        if not patterns and not feedback:
            return {
                "domain": domain,
                "level": "novice",
                "pattern_count": 0,
                "feedback_count": 0,
                "avg_confidence": 0.0,
            }

        avg_confidence = 0.0
        if patterns:
            confidences = [r.metadata.get("confidence", 0) for r in patterns]
            avg_confidence = sum(confidences) / len(confidences)

        total = len(patterns) + len(feedback)
        if total >= 20 and avg_confidence >= 0.7:
            level = "expert"
        elif total >= 10 and avg_confidence >= 0.5:
            level = "proficient"
        elif total >= 5:
            level = "intermediate"
        else:
            level = "beginner"

        return {
            "domain": domain,
            "level": level,
            "pattern_count": len(patterns),
            "feedback_count": len(feedback),
            "avg_confidence": avg_confidence,
        }
