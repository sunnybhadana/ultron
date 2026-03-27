"""Query pipeline for answering questions using RAG."""

import logging
from typing import Optional

from ultron.models import SearchResult
from ultron.config import UltronConfig
from ultron.llm import get_llm_provider, LLMProvider
from ultron.embeddings import LocalEmbedder

logger = logging.getLogger(__name__)


class QueryPipeline:
    """Orchestrates the query/question answering workflow.

    Pipeline steps:
    1. Accept a question string
    2. Query vector store for top-k relevant chunks
    3. Build prompt using system prompt template with injected context
    4. Send to LLM
    5. Return answer with source citations
    """

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        vector_store=None,
        top_k: Optional[int] = None,
    ):
        """Initialize the query pipeline.

        Args:
            llm_provider: LLM provider instance. Will be auto-initialized if None.
            vector_store: Vector store instance. Will be auto-initialized if None.
            top_k: Number of top results to retrieve. Defaults to config value.
        """
        self.llm = llm_provider or get_llm_provider()
        self.vector_store = vector_store
        self.embedder = LocalEmbedder()
        self.top_k = top_k or UltronConfig.RETRIEVAL_TOP_K

        if self.vector_store is None:
            self._init_vector_store()

        logger.info(f"QueryPipeline initialized (top_k={self.top_k})")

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

    def ask(
        self,
        question: str,
        collection: str = "default",
        top_k: Optional[int] = None,
    ) -> dict:
        """Answer a question using RAG.

        Args:
            question: The question to answer.
            collection: Vector store collection to search.
            top_k: Number of top results to retrieve. Overrides default if specified.

        Returns:
            Dictionary with answer and sources:
            {
                "question": str,
                "answer": str,
                "sources": list[dict],  # Each: {"text": str, "source": str, "page": Optional[int], "score": float}
                "num_sources": int,
                "status": "success" or "error",
                "error": Optional[str]
            }
        """
        try:
            logger.info(f"Processing question: {question[:100]}...")

            k = top_k or self.top_k

            # Step 1: Embed the question
            question_embedding = self.embedder.embed([question])[0]
            logger.debug("Question embedded")

            # Step 2: Query vector store
            if not self.vector_store:
                raise RuntimeError(
                    "Vector store not available. Please initialize it first."
                )

            search_results = self.vector_store.search(
                embedding=question_embedding,
                k=k,
                collection=collection,
            )

            logger.info(f"Retrieved {len(search_results)} relevant chunk(s)")

            if not search_results:
                return {
                    "question": question,
                    "answer": (
                        "I don't have enough information to answer your question. "
                        "The knowledge base appears to be empty or doesn't contain "
                        "relevant information."
                    ),
                    "sources": [],
                    "num_sources": 0,
                    "status": "success",
                }

            # Step 2b: Strict mode — filter out low-relevance chunks
            if UltronConfig.STRICT_RAG_MODE:
                threshold = UltronConfig.STRICT_SIMILARITY_THRESHOLD
                filtered = [r for r in search_results if r.score >= threshold]
                logger.info(
                    f"Strict mode: {len(filtered)}/{len(search_results)} chunks "
                    f"passed threshold {threshold:.2f} "
                    f"(best score: {search_results[0].score:.3f})"
                )
                if not filtered:
                    best = search_results[0].score
                    return {
                        "question": question,
                        "answer": "I don't have information about this in my knowledge base.",
                        "sources": [],
                        "num_sources": 0,
                        "status": "success",
                        "strict_rejected": True,
                        "best_score": best,
                    }
                search_results = filtered

            # Step 3: Build context from search results
            context_parts = []
            for i, result in enumerate(search_results, 1):
                source_info = self._format_source_info(result)
                context_parts.append(
                    f"[{i}] {source_info}\n{result.text}"
                )

            context = "\n\n".join(context_parts)
            logger.debug(f"Built context from {len(search_results)} sources")

            # Step 4: Build prompt — use strict variant when strict mode is on
            prompt_template = (
                UltronConfig.STRICT_SYSTEM_PROMPT
                if UltronConfig.STRICT_RAG_MODE
                else UltronConfig.SYSTEM_PROMPT
            )
            system_prompt = prompt_template.format(
                context=context,
                question=question,
            )

            # Step 5: Get answer from LLM
            answer = self.llm.generate(
                prompt=question,
                system=system_prompt,
            )

            logger.info("LLM generated answer")

            # Step 6: Format sources
            sources = [
                {
                    "text": result.text[:200],  # Preview only
                    "source": result.source,
                    "page": result.page,
                    "score": result.score,
                }
                for result in search_results
            ]

            return {
                "question": question,
                "answer": answer,
                "sources": sources,
                "num_sources": len(sources),
                "status": "success",
            }

        except Exception as e:
            error_msg = f"Query failed: {e}"
            logger.error(error_msg)
            return {
                "question": question,
                "answer": "An error occurred while processing your question.",
                "sources": [],
                "num_sources": 0,
                "status": "error",
                "error": str(e),
            }

    def chat(self, collection: str = "default") -> None:
        """Start an interactive chat loop.

        Reads questions from stdin and prints answers to stdout until user quits.

        Args:
            collection: Vector store collection to search.
        """
        logger.info("Starting interactive chat mode")
        print("\n" + "=" * 60)
        print("Ultron Chat Mode")
        print("=" * 60)
        print("Type your question and press Enter.")
        print("Type 'quit' or 'exit' to end the conversation.\n")

        while True:
            try:
                question = input("You: ").strip()

                if not question:
                    continue

                if question.lower() in ("quit", "exit"):
                    print("Goodbye!")
                    break

                # Get answer
                result = self.ask(question, collection=collection)

                # Print answer
                print(f"\nUltron: {result['answer']}\n")

                # Print sources if available
                if result["sources"]:
                    print("Sources:")
                    for i, source in enumerate(result["sources"], 1):
                        source_str = f"  [{i}] {source['source']}"
                        if source["page"]:
                            source_str += f" (page {source['page']})"
                        source_str += f" [score: {source['score']:.3f}]"
                        print(source_str)
                    print()

            except KeyboardInterrupt:
                print("\n\nChat interrupted. Goodbye!")
                break
            except Exception as e:
                logger.error(f"Chat error: {e}")
                print(f"Error: {e}\n")

    def _format_source_info(self, result: SearchResult) -> str:
        """Format source information from a search result.

        Args:
            result: Search result from vector store.

        Returns:
            Formatted source info string.
        """
        source = result.source
        if result.page is not None:
            source += f" (page {result.page})"

        chunk_idx = result.metadata.get("chunk_index")
        if chunk_idx is not None:
            source += f" [chunk {chunk_idx}]"

        return f"**Source: {source}**"
