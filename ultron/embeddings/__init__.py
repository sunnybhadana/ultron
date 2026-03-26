"""Embeddings module for text vectorization."""

from ultron.embeddings.base import Embedder
from ultron.embeddings.local_embedder import LocalEmbedder

__all__ = ["Embedder", "LocalEmbedder"]
