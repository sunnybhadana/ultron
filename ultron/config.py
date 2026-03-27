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

    # ── Memory & Learning ──────────────────────────────────────────
    MEMORY_COLLECTION: str = "ultron_memory"
    FEEDBACK_COLLECTION: str = "ultron_feedback"
    PATTERNS_COLLECTION: str = "ultron_patterns"
    MEMORY_TOP_K: int = int(os.getenv("MEMORY_TOP_K", "3"))
    PATTERN_CONFIDENCE_THRESHOLD: float = float(os.getenv("PATTERN_CONFIDENCE_THRESHOLD", "0.3"))
    PATTERN_REINFORCE_AMOUNT: float = 0.1
    PATTERN_DECAY_AMOUNT: float = 0.05
    MEMORY_ENABLED: bool = os.getenv("MEMORY_ENABLED", "true").lower() == "true"

    # ── Agent Pipeline ─────────────────────────────────────────────
    AGENT_ENABLED: bool = os.getenv("AGENT_ENABLED", "true").lower() == "true"
    AGENT_MAX_RETRIES: int = int(os.getenv("AGENT_MAX_RETRIES", "2"))
    AGENT_VERIFY_OUTPUT: bool = os.getenv("AGENT_VERIFY_OUTPUT", "true").lower() == "true"

    # ── Code-Aware Chunking ────────────────────────────────────────
    CODE_CHUNK_SIZE: int = int(os.getenv("CODE_CHUNK_SIZE", "800"))
    CODE_CHUNK_OVERLAP: int = int(os.getenv("CODE_CHUNK_OVERLAP", "100"))

    # ── Strict RAG Mode ────────────────────────────────────────────
    # When True: answers are strictly limited to ingested documents.
    # Queries whose best-matching chunk scores below the threshold
    # will be refused rather than answered from LLM training data.
    STRICT_RAG_MODE: bool = os.getenv("STRICT_RAG_MODE", "false").lower() == "true"
    # Cosine similarity threshold [0.0–1.0]. Chunks below this score
    # are considered not relevant enough. Tune up for tighter grounding.
    STRICT_SIMILARITY_THRESHOLD: float = float(
        os.getenv("STRICT_SIMILARITY_THRESHOLD", "0.35")
    )

    # ── RAG Prompt ─────────────────────────────────────────────────
    SYSTEM_PROMPT: str = """You are Ultron, an advanced AI knowledge assistant.
Answer the user's question based ONLY on the provided context.
If the context doesn't contain enough information, say so clearly.
Always cite your sources — mention document name and page/section.

Context:
{context}

---
User Question: {question}"""

    # Strict variant — used when STRICT_RAG_MODE=true
    STRICT_SYSTEM_PROMPT: str = """You are Ultron, an advanced AI knowledge assistant.
You MUST answer ONLY from the context provided below.
Do NOT use any knowledge from your training data.
If the answer cannot be found in the provided context, respond with exactly:
"I don't have information about this in my knowledge base."
Always cite your sources — mention document name and page/section.

Context:
{context}

---
User Question: {question}"""

    # ── Agent System Prompt ───────────────────────────────────────
    AGENT_SYSTEM_PROMPT: str = """You are Ultron, an advanced AI knowledge assistant that learns and improves over time.

You have access to:
1. KNOWLEDGE BASE — Documents and code the user has ingested
2. MEMORY — Past interactions, corrections, and learned patterns
3. DOMAIN EXPERTISE — Patterns you've learned from repeated work in specific domains

INSTRUCTIONS:
- Answer based on the provided context (knowledge + memory)
- If you have learned patterns for this domain, apply them
- If past corrections are relevant, avoid repeating the same mistakes
- Always cite your sources — document name and page/section
- If you're generating code, follow the patterns and conventions from ingested codebases
- If context is insufficient, say so clearly

{memory_context}

Knowledge Context:
{context}

---
User Question: {question}"""

    # Strict agent variant — used when STRICT_RAG_MODE=true
    STRICT_AGENT_SYSTEM_PROMPT: str = """You are Ultron, an advanced AI knowledge assistant that learns and improves over time.

You MUST answer ONLY from the knowledge base and memory context provided below.
Do NOT use any knowledge from your training data.
If the answer cannot be found in the provided context, respond with exactly:
"I don't have information about this in my knowledge base."
Always cite your sources — document name and page/section.

{memory_context}

Knowledge Context:
{context}

---
User Question: {question}"""

    @classmethod
    def ensure_dirs(cls):
        """Create required data directories."""
        Path(cls.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.TOOLS_SCREENSHOT_DIR).mkdir(parents=True, exist_ok=True)
