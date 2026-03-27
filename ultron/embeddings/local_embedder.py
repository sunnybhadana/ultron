"""Local embedder using sentence-transformers.

Supports two backends:
  1. PyTorch (default) — requires torch >= 2.4 + sentence-transformers
  2. ONNX Runtime (fallback) — works without PyTorch, lighter weight

The embedder auto-detects which backend is available and uses the best one.
You can force a backend via the EMBEDDING_BACKEND env var or config:
  EMBEDDING_BACKEND=onnx   → always use ONNX
  EMBEDDING_BACKEND=torch  → always use PyTorch (error if unavailable)
  EMBEDDING_BACKEND=auto   → try PyTorch first, then ONNX (default)
"""

import logging
import os
import time
from typing import Optional

from ultron.embeddings.base import Embedder
from ultron.config import UltronConfig


logger = logging.getLogger(__name__)


def _torch_available() -> bool:
    """Check if a usable PyTorch is installed."""
    try:
        import torch
        # sentence-transformers >= 3.x requires torch >= 2.4
        major, minor = int(torch.__version__.split(".")[0]), int(torch.__version__.split(".")[1])
        if (major, minor) < (2, 4):
            logger.debug(f"PyTorch {torch.__version__} found but >= 2.4 required for sentence-transformers")
            return False
        return True
    except Exception:
        return False


def _onnx_available() -> bool:
    """Check if ONNX Runtime is installed."""
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


class LocalEmbedder(Embedder):
    """Generates embeddings using sentence-transformers locally.

    Lazy-loads the model on first use to avoid overhead during initialization.
    Auto-selects between PyTorch and ONNX Runtime backends.
    """

    def __init__(
        self,
        model_name: str = UltronConfig.EMBEDDING_MODEL,
        batch_size: int = 32,
        backend: Optional[str] = None,
    ):
        """Initialize the local embedder.

        Args:
            model_name: Name of the sentence-transformer model to use.
            batch_size: Batch size for embedding operations.
            backend: Force a backend — "torch", "onnx", or "auto" (default).
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._backend = backend or os.environ.get("EMBEDDING_BACKEND", "auto").lower()
        self._resolved_backend: Optional[str] = None
        logger.info(f"LocalEmbedder initialized with model: {model_name}")

    def _load_model(self):
        """Lazy-load the embedding model using the best available backend."""
        if self._model is not None:
            return

        logger.info(f"Loading embedding model: {self.model_name} (backend={self._backend})")
        start_time = time.time()

        if self._backend == "torch":
            self._load_torch()
        elif self._backend == "onnx":
            self._load_onnx()
        else:
            # Auto: try torch first, then onnx
            if _torch_available():
                try:
                    self._load_torch()
                except Exception as e:
                    logger.warning(f"PyTorch backend failed ({e}), trying ONNX fallback")
                    self._load_onnx()
            else:
                logger.info("PyTorch unavailable or too old, using ONNX backend")
                self._load_onnx()

        load_time = time.time() - start_time
        logger.info(f"Model loaded ({self._resolved_backend} backend) in {load_time:.2f}s")

    def _load_torch(self):
        """Load model via sentence-transformers + PyTorch."""
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._resolved_backend = "torch"
        except Exception as e:
            logger.error(f"Failed to load model via PyTorch: {e}")
            raise

    def _load_onnx(self):
        """Load model via ONNX Runtime — no PyTorch needed.

        Uses the Hugging Face optimum library or a manual tokenizer + ONNX model.
        Falls back to a minimal tokenizer + onnxruntime pipeline.
        """
        # Try the clean path: sentence-transformers with ONNX backend (v3+)
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, backend="onnx")
            self._resolved_backend = "onnx (sentence-transformers)"
            return
        except Exception as e:
            logger.debug(f"sentence-transformers ONNX backend failed: {e}")

        # Fallback: manual ONNX Runtime pipeline
        try:
            self._model = _OnnxEmbedder(self.model_name)
            self._resolved_backend = "onnx (manual)"
            return
        except Exception as e:
            logger.error(f"ONNX fallback also failed: {e}")
            raise RuntimeError(
                "Could not load embedding model. Install one of:\n"
                "  pip install torch>=2.4          (PyTorch backend)\n"
                "  pip install onnxruntime          (ONNX backend)\n"
                f"Underlying error: {e}"
            )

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
            if isinstance(self._model, _OnnxEmbedder):
                embeddings = self._model.encode(texts, batch_size=self.batch_size)
            else:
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
                f"({avg_time * 1000:.1f}ms per text)"
            )

            return [emb.tolist() if hasattr(emb, "tolist") else list(emb) for emb in embeddings]

        except Exception as e:
            logger.error(f"Error during embedding: {e}")
            raise

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        self._load_model()
        if isinstance(self._model, _OnnxEmbedder):
            return self._model.dimension
        return self._model.get_sentence_embedding_dimension()


# ──────────────────────────────────────────────────────────────────────
#  Lightweight ONNX-only embedder (no PyTorch dependency)
# ──────────────────────────────────────────────────────────────────────


class _OnnxEmbedder:
    """Minimal ONNX Runtime embedder using Hugging Face tokenizers.

    Downloads the ONNX-exported model from Hugging Face Hub (or a local path)
    and runs inference purely through onnxruntime — zero PyTorch dependency.
    """

    # Well-known short names → full Hugging Face repo IDs
    _REPO_ALIASES: dict[str, str] = {
        "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
        "all-MiniLM-L12-v2": "sentence-transformers/all-MiniLM-L12-v2",
        "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
        "paraphrase-MiniLM-L6-v2": "sentence-transformers/paraphrase-MiniLM-L6-v2",
        "multi-qa-MiniLM-L6-cos-v1": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    }

    def __init__(self, model_name: str):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download

        self.np = np

        # Resolve short model names to full repo IDs
        repo_id = self._REPO_ALIASES.get(model_name, model_name)
        # If still no slash, assume sentence-transformers org
        if "/" not in repo_id:
            repo_id = f"sentence-transformers/{repo_id}"

        logger.info(f"ONNX: downloading model from {repo_id}")

        # Download ONNX model from Hugging Face Hub
        # sentence-transformers repos store ONNX files in onnx/ subfolder
        model_path = None
        for filename in ["onnx/model.onnx", "onnx/model_quantized.onnx", "model.onnx"]:
            try:
                model_path = hf_hub_download(repo_id=repo_id, filename=filename)
                logger.debug(f"Downloaded {filename}")
                break
            except Exception:
                continue

        if model_path is None:
            raise RuntimeError(f"No ONNX model found in repo {repo_id}")

        tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")

        self.session = ort.InferenceSession(model_path)
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(length=512)

        # Determine embedding dimension from a test run
        test_emb = self._encode_single("test")
        self.dimension = len(test_emb)

    def _encode_single(self, text: str) -> list[float]:
        """Encode a single text string."""
        encoded = self.tokenizer.encode(text)
        input_ids = self.np.array([encoded.ids], dtype=self.np.int64)
        attention_mask = self.np.array([encoded.attention_mask], dtype=self.np.int64)

        # Build feeds based on what the model expects
        input_names = [inp.name for inp in self.session.get_inputs()]
        feeds = {}
        if "input_ids" in input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = self.np.zeros_like(input_ids)

        outputs = self.session.run(None, feeds)

        # Mean pooling over token embeddings (output[0] is [batch, seq_len, dim])
        token_embeddings = outputs[0]  # shape: (1, seq_len, hidden_dim)
        mask_expanded = attention_mask[:, :, self.np.newaxis].astype(self.np.float32)
        summed = (token_embeddings * mask_expanded).sum(axis=1)
        counts = mask_expanded.sum(axis=1).clip(min=1e-9)
        pooled = (summed / counts)[0]

        # L2 normalize
        norm = self.np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm

        return pooled.tolist()

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encode a list of texts."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for text in batch:
                results.append(self._encode_single(text))
        return results
