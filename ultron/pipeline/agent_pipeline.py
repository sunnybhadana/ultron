"""Agent pipeline — plan → retrieve → generate → verify → learn loop.

Single Responsibility: Orchestrates the intelligent agent loop.
Open/Closed: New step types can be added without modifying the core loop.
Dependency Inversion: Depends on abstractions (LLMProvider, VectorStore, MemoryStore).
"""

import logging
import time
from typing import Optional

from ultron.models import (
    AgentStep, AgentResult, SearchResult, FeedbackType
)
from ultron.config import UltronConfig
from ultron.llm.base import LLMProvider
from ultron.llm import get_llm_provider
from ultron.vectorstore.base import VectorStore
from ultron.embeddings.base import Embedder
from ultron.embeddings import LocalEmbedder
from ultron.memory.memory_store import MemoryStore
from ultron.memory.domain_detector import DomainDetector
from ultron.memory.pattern_learner import PatternLearner

logger = logging.getLogger(__name__)


VERIFICATION_PROMPT = """You are a code and answer quality verifier.

Review the following response to the user's question.
Check for:
1. Factual accuracy based on the provided sources
2. Code correctness (if code is present) — syntax, logic, best practices
3. Whether the answer actually addresses the question
4. Any obvious mistakes or anti-patterns

Question: {question}
Domain: {domain}

Sources used:
{sources}

Learned patterns to apply:
{patterns}

Response to verify:
{response}

If the response is GOOD, reply with: VERIFIED: [brief reason]
If there are issues, reply with: ISSUES: [list each issue and how to fix it]
"""

REFINEMENT_PROMPT = """Improve the following response based on the identified issues.

Original question: {question}

Original response:
{response}

Issues found:
{issues}

Context (knowledge base):
{context}

Patterns to follow:
{patterns}

Generate an improved response that fixes all identified issues.
"""


class AgentPipeline:
    """Intelligent agent loop with memory, verification, and learning.

    This replaces the simple QueryPipeline with:
    1. PLAN — Detect domain, retrieve memory, plan approach
    2. RETRIEVE — Get relevant knowledge + past feedback + patterns
    3. GENERATE — Build context-rich prompt and get LLM response
    4. VERIFY — Self-check the response for quality (optional)
    5. LEARN — Record interaction for future learning

    The agent gets smarter because:
    - It retrieves corrections from past mistakes (avoids repeating errors)
    - It applies learned patterns for the detected domain
    - It self-verifies output and can retry with corrections
    - Every interaction feeds back into the memory system
    """

    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        vector_store: Optional[VectorStore] = None,
        memory_store: Optional[MemoryStore] = None,
        embedder: Optional[Embedder] = None,
    ):
        self._llm = llm or get_llm_provider()
        self._embedder = embedder or LocalEmbedder()
        self._domain_detector = DomainDetector()

        # Initialize vector store
        self._vector_store = vector_store
        if self._vector_store is None:
            self._init_vector_store()

        # Initialize memory
        self._memory = memory_store
        if self._memory is None and self._vector_store:
            self._memory = MemoryStore(self._vector_store)

        # Initialize pattern learner
        self._pattern_learner = None
        if self._memory:
            self._pattern_learner = PatternLearner(self._memory, self._llm)

        logger.info("AgentPipeline initialized")

    def _init_vector_store(self):
        """Initialize vector store from config."""
        try:
            from ultron.vectorstore import ChromaVectorStore
            self._vector_store = ChromaVectorStore(
                persist_dir=UltronConfig.CHROMA_PERSIST_DIR
            )
        except Exception as e:
            logger.warning(f"Failed to initialize vector store: {e}")

    # ── Main Entry Point ───────────────────────────────────────────

    def ask(
        self,
        question: str,
        collection: str = "default",
        top_k: Optional[int] = None,
    ) -> AgentResult:
        """Process a question through the full agent loop.

        Args:
            question: The user's question.
            collection: Knowledge base collection to search.
            top_k: Number of knowledge chunks to retrieve.

        Returns:
            AgentResult with answer, steps, sources, and metadata.
        """
        k = top_k or UltronConfig.RETRIEVAL_TOP_K
        steps = []
        start_time = time.time()

        try:
            # ── STEP 1: PLAN ───────────────────────────────────────
            plan_step = self._step_plan(question)
            steps.append(plan_step)
            domain = plan_step.output_data

            # ── STEP 2: RETRIEVE ───────────────────────────────────
            retrieve_step, knowledge, memory_context = self._step_retrieve(
                question, collection, k, domain
            )
            steps.append(retrieve_step)

            # ── STEP 3: GENERATE ───────────────────────────────────
            generate_step, answer = self._step_generate(
                question, knowledge, memory_context, domain
            )
            steps.append(generate_step)

            # ── STEP 4: VERIFY (optional) ──────────────────────────
            if UltronConfig.AGENT_VERIFY_OUTPUT:
                verify_step, verified, issues = self._step_verify(
                    question, answer, knowledge, memory_context, domain
                )
                steps.append(verify_step)

                # If issues found, refine and retry
                if not verified and UltronConfig.AGENT_MAX_RETRIES > 0:
                    refine_step, answer = self._step_refine(
                        question, answer, issues, knowledge, memory_context, domain
                    )
                    steps.append(refine_step)

            # ── STEP 5: LEARN ──────────────────────────────────────
            learn_step = self._step_learn(question, answer, domain)
            steps.append(learn_step)

            # Build sources list
            sources = [
                {
                    "text": r.text[:200],
                    "source": r.source,
                    "page": r.page,
                    "score": r.score,
                }
                for r in knowledge
            ]

            duration_ms = int((time.time() - start_time) * 1000)
            logger.info(
                f"Agent completed in {duration_ms}ms, {len(steps)} steps, "
                f"domain={domain}"
            )

            return AgentResult(
                question=question,
                answer=answer,
                steps=steps,
                sources=sources,
                domain_detected=domain,
                patterns_applied=[
                    s.output_data for s in steps
                    if s.step_type == "retrieve" and "patterns" in s.output_data
                ],
                status="success",
            )

        except Exception as e:
            logger.error(f"Agent pipeline failed: {e}")
            return AgentResult(
                question=question,
                answer=f"I encountered an error while processing your question: {e}",
                steps=steps,
                status="error",
                error=str(e),
            )

    # ── Individual Steps ───────────────────────────────────────────

    def _step_plan(self, question: str) -> AgentStep:
        """Detect domain and plan the approach."""
        start = time.time()
        domain = self._domain_detector.detect(question) or "general"
        duration = int((time.time() - start) * 1000)

        logger.info(f"Domain detected: {domain}")
        return AgentStep(
            step_type="plan",
            input_data=question,
            output_data=domain,
            duration_ms=duration,
        )

    def _step_retrieve(
        self, question: str, collection: str, top_k: int, domain: str
    ) -> tuple[AgentStep, list[SearchResult], str]:
        """Retrieve knowledge, feedback, and patterns."""
        start = time.time()

        # Retrieve from knowledge base
        knowledge = []
        if self._vector_store:
            knowledge = self._vector_store.query(
                query_text=question, collection=collection, top_k=top_k
            )

            # Strict mode — drop chunks that don't meet the similarity threshold
            if UltronConfig.STRICT_RAG_MODE and knowledge:
                threshold = UltronConfig.STRICT_SIMILARITY_THRESHOLD
                knowledge = [r for r in knowledge if r.score >= threshold]
                logger.info(
                    f"Strict mode: {len(knowledge)} chunk(s) passed threshold {threshold:.2f}"
                )

        # Retrieve from memory
        memory_parts = []
        if self._memory and UltronConfig.MEMORY_ENABLED:
            memory_ctx = self._memory.retrieve_all_context(question, domain)

            # Format feedback into context
            if memory_ctx["feedback"]:
                feedback_text = "\n".join(
                    f"- {r.text}" for r in memory_ctx["feedback"]
                )
                memory_parts.append(
                    f"Past feedback (learn from these):\n{feedback_text}"
                )

            # Format patterns into context
            if memory_ctx["patterns"]:
                pattern_text = "\n".join(
                    f"- {r.text}" for r in memory_ctx["patterns"]
                )
                memory_parts.append(
                    f"Learned patterns (apply these):\n{pattern_text}"
                )

            # Format memories
            if memory_ctx["memories"]:
                mem_text = "\n".join(
                    f"- {r.text}" for r in memory_ctx["memories"]
                )
                memory_parts.append(f"Relevant memories:\n{mem_text}")

        memory_context = "\n\n".join(memory_parts) if memory_parts else ""
        duration = int((time.time() - start) * 1000)

        output = (
            f"Retrieved {len(knowledge)} knowledge chunks, "
            f"memory: {len(memory_parts)} sections"
        )

        return (
            AgentStep(
                step_type="retrieve",
                input_data=question,
                output_data=output,
                duration_ms=duration,
            ),
            knowledge,
            memory_context,
        )

    def _step_generate(
        self,
        question: str,
        knowledge: list[SearchResult],
        memory_context: str,
        domain: str,
    ) -> tuple[AgentStep, str]:
        """Generate the answer using LLM with full context."""
        start = time.time()

        # Build knowledge context
        context_parts = []
        for i, result in enumerate(knowledge, 1):
            source = result.source
            if result.page is not None:
                source += f" (page {result.page})"
            context_parts.append(f"[{i}] **Source: {source}**\n{result.text}")

        context = "\n\n".join(context_parts) if context_parts else "No relevant documents found."

        # Build the full prompt — strict variant locks LLM to context only
        prompt_template = (
            UltronConfig.STRICT_AGENT_SYSTEM_PROMPT
            if UltronConfig.STRICT_RAG_MODE
            else UltronConfig.AGENT_SYSTEM_PROMPT
        )
        system_prompt = prompt_template.format(
            memory_context=memory_context or "No memory context available.",
            context=context,
            question=question,
        )

        answer = self._llm.generate(prompt=question, system=system_prompt)
        duration = int((time.time() - start) * 1000)

        return (
            AgentStep(
                step_type="generate",
                input_data=f"domain={domain}, sources={len(knowledge)}",
                output_data=f"Generated {len(answer)} chars",
                duration_ms=duration,
            ),
            answer,
        )

    def _step_verify(
        self,
        question: str,
        answer: str,
        knowledge: list[SearchResult],
        memory_context: str,
        domain: str,
    ) -> tuple[AgentStep, bool, str]:
        """Verify the generated answer for quality."""
        start = time.time()

        sources_text = "\n".join(
            f"- {r.source}: {r.text[:150]}" for r in knowledge[:5]
        )
        patterns_text = memory_context if memory_context else "None"

        prompt = VERIFICATION_PROMPT.format(
            question=question,
            domain=domain,
            sources=sources_text,
            patterns=patterns_text,
            response=answer,
        )

        try:
            verification = self._llm.generate(prompt=prompt)
            verified = verification.strip().startswith("VERIFIED")
            issues = "" if verified else verification
        except Exception as e:
            logger.warning(f"Verification failed: {e}")
            verified = True  # Don't block on verification failure
            issues = ""

        duration = int((time.time() - start) * 1000)

        return (
            AgentStep(
                step_type="verify",
                input_data=f"Verifying {len(answer)} char response",
                output_data="PASSED" if verified else f"ISSUES: {issues[:200]}",
                success=verified,
                duration_ms=duration,
            ),
            verified,
            issues,
        )

    def _step_refine(
        self,
        question: str,
        original_answer: str,
        issues: str,
        knowledge: list[SearchResult],
        memory_context: str,
        domain: str,
    ) -> tuple[AgentStep, str]:
        """Refine the answer based on verification issues."""
        start = time.time()

        context = "\n\n".join(
            f"[{i}] {r.text}" for i, r in enumerate(knowledge[:5], 1)
        )

        prompt = REFINEMENT_PROMPT.format(
            question=question,
            response=original_answer,
            issues=issues,
            context=context,
            patterns=memory_context or "None",
        )

        try:
            refined = self._llm.generate(prompt=prompt)
        except Exception as e:
            logger.warning(f"Refinement failed: {e}, using original")
            refined = original_answer

        duration = int((time.time() - start) * 1000)

        return (
            AgentStep(
                step_type="refine",
                input_data=f"Refining based on: {issues[:100]}",
                output_data=f"Refined {len(refined)} chars",
                duration_ms=duration,
            ),
            refined,
        )

    def _step_learn(self, question: str, answer: str, domain: str) -> AgentStep:
        """Record the interaction in memory for future learning."""
        start = time.time()

        if self._memory and UltronConfig.MEMORY_ENABLED:
            # Store this interaction as a general memory
            memory_text = (
                f"Q: {question}\n"
                f"A: {answer[:500]}\n"
                f"Domain: {domain}"
            )
            self._memory.store_memory(
                text=memory_text,
                domain=domain,
                metadata={"type": "interaction"},
            )

        duration = int((time.time() - start) * 1000)

        return AgentStep(
            step_type="learn",
            input_data=f"Recording interaction (domain={domain})",
            output_data="Stored in memory",
            duration_ms=duration,
        )

    # ── Convenience Methods ────────────────────────────────────────

    def get_expertise(self, domain: str) -> dict:
        """Check Ultron's expertise level for a domain.

        Args:
            domain: Domain to check (e.g., 'java', 'spring-boot').

        Returns:
            Expertise assessment dict.
        """
        if self._pattern_learner:
            return self._pattern_learner.get_domain_expertise_level(domain)
        return {"domain": domain, "level": "novice", "pattern_count": 0}

    def trigger_learning(self, domain: str, context: str = "") -> list[str]:
        """Manually trigger pattern learning for a domain.

        Args:
            domain: Domain to analyze.
            context: Optional context to focus learning.

        Returns:
            List of new/reinforced pattern IDs.
        """
        if self._pattern_learner:
            return self._pattern_learner.learn_from_feedback(domain, context)
        return []

    @property
    def memory_store(self) -> Optional[MemoryStore]:
        """Access the memory store for external feedback submission."""
        return self._memory
