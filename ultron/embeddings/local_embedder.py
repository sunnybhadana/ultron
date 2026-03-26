"""Local embedder using sentence-transformers."""

import logging
import time
from typing import Optional

from ultron.embeddings.base import Embedder
from ultron.config import UltronConfig


logger = logging.getLogger(__name__)


class LocalEmbedder(Embedder):
    """Generates embeddings using sentence-transformers locally.

    Lazy-loads the model on first use to avoid overhead during initialization.
    Handles batching for large text lists.
    """

    def __init__(
        self,
        model_name: str = UltronConfig.EMBEDDING_MODEL,
        batch_size: int = 32,
    ):
        """Initialize the local embedder.

        Args:
            model_name: Name of the sentence-transformer model to use.
            batch_size: Batch size for embedding operations.
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        logger.info(f"LocalEmbedder initialized with model: {model_name}")

    def _load_model(self):
        """Lazy-load the sentence-transformer model."""
        if self._model is not None:
            return

        logger.info(f"Loading embedding model: {self.model_name}")
        start_time = time.time()

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            load_time = time.time() - start_time
            logger.info(
                f"Model loaded successfully in {load_time:.2f}s. "
                f"Dimension: {self._model.get_sentence_embedding_dimension()}"
            )
        except ImportError:
            logger.error(
                "sentence-transformers not installed. "
                "Install it with: pip install sentence-transformers"
            )
            raise
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            logger.warning("Empty text list provided to embed()")
            return []

        self._load_model()

        logger.debug(f"Embedding {len(texts)} texts with batch_size={self.batch_size}")
        start_time = time.time()

        try:
            embeddings = self._model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_tensor=False,
                show_progress_bar=False,
            )

            embed_time = time.time() - start_time
            avg_time = embed_time / len(texts) if texts else 0
            logger.debug(
                f"Embedded {len(texts)} texts in {embed_time:.2f}s "
                f"({avg_time*1000:.1f}ms per text)"
            )

            # Convert to list of lists if needed
            return [emb.tolist() if hasattr(emb, "tolist") else emb for emb in embeddings]

        except Exception as e:
            logger.error(f"Error during embedding: {e}")
            raise

    def get_dimension(self) -> int:
        """Get the embedding dimension.

        Returns:
            The dimension of the embedding vectors.
        """
        self._load_model()
        return self._model.get_sentence_embedding_dimension()
