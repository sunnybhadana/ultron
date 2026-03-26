"""Centralized configuration for Ultron."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Project Paths ────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "ultron_data"
CHROMA_PERSIST_DIR = str(DATA_DIR / "chroma_db")


class UltronConfig:
    """All configurable values in one place."""

    # ── Embedding ──────────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")  # local | openai | cohere

    # ── Chunking ───────────────────────────────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ── Vector Store ───────────────────────────────────────────────
    VECTOR_STORE: str = os.getenv("VECTOR_STORE", "chroma")  # chroma | pinecone | qdrant
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", CHROMA_PERSIST_DIR)

    # ── LLM ────────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "claude")  # claude | openai | ollama
    LLM_MODEL: str = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))

    # ── Web Ingestor ───────────────────────────────────────────────
    WEB_USE_PLAYWRIGHT: bool = os.getenv("WEB_USE_PLAYWRIGHT", "false").lower() == "true"
    WEB_RESPECT_ROBOTS: bool = os.getenv("WEB_RESPECT_ROBOTS", "true").lower() == "true"

    # ── OCR ─────────────────────────────────────────────────────────
    OCR_ENABLED: bool = os.getenv("OCR_ENABLED", "true").lower() == "true"
    OCR_LANGUAGE: str = os.getenv("OCR_LANGUAGE", "eng")

    # ── Tools (Desktop Automation) ─────────────────────────────────
    TOOLS_SCREENSHOT_DIR: str = os.getenv("TOOLS_SCREENSHOT_DIR", str(DATA_DIR / "screenshots"))
    TOOLS_DEFAULT_DELAY: float = float(os.getenv("TOOLS_DEFAULT_DELAY", "0.1"))
    TOOLS_FAILSAFE: bool = os.getenv("TOOLS_FAILSAFE", "true").lower() == "true"

    # ── RAG Prompt ─────────────────────────────────────────────────
    SYSTEM_PROMPT: str = """You are Ultron, an advanced AI knowledge assistant.
Answer the user's question based ONLY on the provided context.
If the context doesn't contain enough information, say so clearly.
Always cite your sources — mention document name and page/section.

Context:
{context}

---
User Question: {question}"""

    @classmethod
    def ensure_dirs(cls):
        """Create required data directories."""
        Path(cls.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.TOOLS_SCREENSHOT_DIR).mkdir(parents=True, exist_ok=True)
