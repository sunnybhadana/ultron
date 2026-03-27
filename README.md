# Ultron — AI Knowledge Agent

Ultron is an AI-powered knowledge agent that ingests information from any source — files, web pages, images — stores it in a vector database, and answers questions with source citations. It also includes a full desktop automation toolkit for controlling your keyboard, mouse, screen, and windows programmatically.

```
Ingest → Parse → Chunk → Embed → Store → Query → Answer → Learn
```

## Features

**Knowledge Pipeline**
- Ingest PDFs, Word documents, text files, web pages, and images
- Automatic text extraction with OCR fallback for scanned documents
- Smart chunking that respects paragraph/sentence/heading boundaries
- Code-aware chunking — keeps functions and classes intact, detects Java/Python/JS/Go/Rust
- Local vector embeddings (no API key needed) via sentence-transformers
- Persistent ChromaDB storage — your knowledge base survives restarts
- RAG-powered Q&A with source citations (document name, page number)
- Interactive chat mode for multi-turn conversations

**Learning & Memory System**
- Feedback loop — mark responses as good/bad or provide corrections
- Pattern learning — Ultron extracts recurring rules from your feedback
- Domain detection — automatically classifies queries (java, spring-boot, python, etc.)
- Progressive expertise — tracks expertise level per domain (novice → beginner → intermediate → proficient → expert)
- Agent pipeline — plan → retrieve → generate → verify → learn loop
- Self-verification — checks its own output for quality before responding
- Memory persistence — corrections and patterns survive restarts

**Desktop Automation Tools**
- Keyboard control — type text, press keys, hotkeys
- Mouse control — click, drag, scroll, get position
- Screen capture — screenshots, locate images on screen
- OCR — read text directly from your screen
- Window management — list, focus, resize, move, minimize/maximize windows
- Clipboard — copy, paste, clear

**Vision Agent — Autonomous Desktop Control**
- Tell Ultron what to do in plain English: `"open linkedin in chrome"`
- Two-speed execution: instant skill replay (0 LLM calls) for known tasks, vision discovery for new ones
- Skill memory — learned action sequences are saved and replayed automatically on future similar tasks
- Parameter substitution — one skill covers many variations: `"open {url} in chrome"` matches any URL
- Checkpoint-only screenshots — LLM is called only at key decision points, not every step
- Teach mode — define skills manually by entering steps interactively
- Works with Claude (vision API) or Ollama (text-only fallback)

**Architecture**
- Plugin-based ingestors — add new file types by dropping one file
- Swappable components — change vector DB, embeddings, or LLM provider without touching other code
- SOLID principles throughout — single responsibility, open/closed, dependency inversion
- Offline capable — local embeddings + Ollama = no internet needed

---

## Quick Start

### 1. Install

```bash
# Clone the repo
git clone https://github.com/your-username/ultron.git
cd ultron

# Create virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install
pip install -e .

# Or install everything including optional dependencies
pip install -e ".[all]"
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your API keys
```

At minimum, set one LLM provider:

| Provider | What to set | API key needed? |
|----------|-------------|-----------------|
| Claude (default) | `LLM_PROVIDER=claude` | Yes — `ANTHROPIC_API_KEY` |
| OpenAI | `LLM_PROVIDER=openai` | Yes — `OPENAI_API_KEY` |
| Ollama (offline) | `LLM_PROVIDER=ollama` | No — runs locally |

### 3. System Dependencies

Some features need system packages:

```bash
# OCR support (for image/scanned PDF ingestion + screen reading)
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt install tesseract-ocr

# Playwright (only if ingesting JS-heavy web pages)
playwright install chromium
```

### 4. Use It

```bash
# Ingest a document
ultron ingest report.pdf

# Ingest a whole folder
ultron ingest ./documents/ --recursive

# Ingest a web page
ultron ingest https://example.com/article

# Ask a question
ultron ask "What are the key findings from the Q3 report?"

# Start interactive chat
ultron chat
```

---

## CLI Reference

### Ingestion

```bash
# Single file
ultron ingest /path/to/document.pdf

# Directory (recursive)
ultron ingest /path/to/folder/ --recursive

# URL
ultron ingest https://example.com/article

# Multiple URLs from a file (one URL per line)
ultron ingest --url-list urls.txt

# Specify a collection name
ultron ingest report.pdf --collection project-alpha

# Re-ingest (clears old data for that source, then re-processes)
ultron reingest report.pdf
```

### Querying

```bash
# Single question (uses agent pipeline with memory)
ultron ask "What does the contract say about termination?"

# With specific collection and more context
ultron ask "Summarize the Q3 highlights" --collection quarterly --top-k 10

# Simple mode (basic RAG, no agent loop)
ultron ask "Quick question" --simple

# Interactive chat (supports inline feedback)
ultron chat
ultron chat --collection research-papers
```

### Feedback & Learning

```bash
# After running 'ultron ask', provide feedback:
ultron feedback good                              # Mark last response as good
ultron feedback bad "used wrong syntax"           # Mark as bad with reason
ultron feedback correct "the right answer is..."  # Provide correction (most valuable!)

# In chat mode, use inline commands:
#   /good              — mark last answer as good
#   /bad reason        — mark as bad
#   /correct answer    — provide correction
#   /expertise java    — check expertise level

# Trigger pattern learning manually
ultron memory learn java
ultron memory learn spring-boot

# Check expertise levels
ultron memory expertise java
ultron memory expertise python

# See all domains with expertise
ultron memory domains
```

### Collection Management

```bash
# List all collections
ultron collections

# Show stats for a collection
ultron stats --collection default

# Delete a collection
ultron delete --collection old-project
ultron delete --collection old-project --yes  # skip confirmation
```

### Desktop Automation Tools

```bash
# List all available tools
ultron tools list

# Take a screenshot
ultron tools screenshot
ultron tools screenshot --output ~/Desktop/capture.png
ultron tools screenshot --region 0,0,800,600

# Type text
ultron tools type "Hello, world!"

# Click at screen coordinates
ultron tools click 500 300
ultron tools click 500 300 --button right

# Read text from screen (OCR)
ultron tools read-screen
ultron tools read-screen --region 100,100,400,200

# List open windows
ultron tools windows

# Run any tool action directly
ultron tools run keyboard hotkey keys=ctrl+c
ultron tools run mouse scroll clicks=5
ultron tools run clipboard paste
ultron tools run window focus_window title=Terminal
```

### Vision Agent

The Vision Agent lets Ultron autonomously control your desktop from natural language commands. It uses a two-speed architecture: known tasks execute instantly from cached skill steps, unknown tasks are discovered via LLM vision and then saved for future use.

```bash
# Run a task (auto-detects if skill exists or needs discovery)
ultron agent run "open google chrome"
ultron agent run "search for python tutorials on google"
ultron agent run "open linkedin.com in chrome"

# Force discovery even if a skill exists
ultron agent run "open chrome" --discover

# Preview what steps would run (no execution)
ultron agent preview "open google chrome"

# List all learned skills
ultron agent skills list
ultron agent skills list --domain browser

# Inspect a specific skill's steps
ultron agent skills show skill_abc123

# Delete a skill
ultron agent skills delete skill_abc123 --yes

# Manually teach a skill (interactive step-by-step wizard)
ultron agent teach --name open_spotlight --description "open spotlight search"
```

**How the speed optimization works:**

```
First time running "open linkedin":
  1. No skill found → run discovery loop
  2. LLM vision called only at checkpoints (not every step)
  3. Sequence learned: [cmd+space] → wait → type "chrome" → enter → wait → type "linkedin.com" → enter
  4. Skill saved to library
  Time: ~15-30s

Every time after:
  1. Skill found (semantic match) → replay cached steps
  2. Zero LLM calls — direct tool execution
  3. Same result, no vision required
  Time: ~1-2s
```

**Skill parameters** — a single skill can cover many task variations:

```bash
# Teach once with a {url} parameter
ultron agent teach --name open_url --description "open {url} in chrome"
# (define steps using {url} placeholder)

# Run for any URL — Ultron extracts the value automatically
ultron agent run "open github.com in chrome"
ultron agent run "open stackoverflow.com in chrome"
```

---

## Supported File Types

| Type | Extensions | Library |
|------|-----------|---------|
| PDF | `.pdf` | PyMuPDF + pdfplumber + OCR fallback |
| Word | `.docx`, `.doc` | python-docx (+ textract for legacy .doc) |
| Text | `.txt`, `.md`, `.rst`, `.log` | Built-in Python |
| Data | `.json`, `.yaml`, `.yml`, `.xml`, `.csv` | Built-in + PyYAML |
| Web | `http://`, `https://` | httpx + trafilatura + playwright |
| Images | `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`, `.webp` | pytesseract + Pillow |

---

## Project Structure

```
ultron/
├── main.py                     # CLI entry point (Typer)
├── config.py                   # Centralized configuration
├── models.py                   # Data models: Document, SearchResult, Feedback, etc.
│
├── memory/                     # Learning & memory system
│   ├── __init__.py
│   ├── memory_store.py         # Persistent memory backed by vector store
│   ├── feedback_manager.py     # Processes user feedback (good/bad/correction)
│   ├── pattern_learner.py      # Extracts reusable patterns from feedback
│   └── domain_detector.py      # Classifies queries into knowledge domains
│
├── ingestors/                  # Plugin folder — drop new ingestors here
│   ├── __init__.py             # Auto-discovery of BaseIngestor subclasses
│   ├── base.py                 # BaseIngestor abstract class
│   ├── pdf_ingestor.py         # PDF extraction
│   ├── docx_ingestor.py        # Word document extraction
│   ├── text_ingestor.py        # Plain text / structured data
│   ├── web_ingestor.py         # Web page extraction
│   └── image_ingestor.py       # Image OCR extraction
│
├── chunking/
│   ├── base.py                 # BaseChunker abstract class
│   ├── recursive_chunker.py    # Recursive + heading-aware chunking
│   └── code_chunker.py         # Code-aware chunking (keeps functions intact)
│
├── embeddings/
│   ├── base.py                 # Embedder abstract class
│   └── local_embedder.py       # sentence-transformers implementation
│
├── vectorstore/
│   ├── base.py                 # VectorStore abstract class
│   └── chroma_store.py         # ChromaDB implementation
│
├── llm/
│   ├── base.py                 # LLMProvider abstract class
│   ├── claude_llm.py           # Anthropic Claude
│   └── ollama_llm.py           # Local Ollama
│
├── pipeline/
│   ├── ingest_pipeline.py      # Ingest orchestration
│   ├── query_pipeline.py       # Simple RAG query orchestration
│   └── agent_pipeline.py       # Agent loop: plan → retrieve → generate → verify → learn
│
├── tools/                      # Desktop automation tools
│   ├── __init__.py             # ToolRegistry with auto-discovery
│   ├── base.py                 # BaseTool abstract class
│   ├── keyboard_tool.py        # Keyboard control
│   ├── mouse_tool.py           # Mouse control
│   ├── screen_tool.py          # Screen capture & analysis
│   ├── ocr_tool.py             # Screen OCR
│   ├── window_tool.py          # Window management
│   └── clipboard_tool.py       # Clipboard access
│
├── agent/                      # Vision Agent — autonomous desktop automation
│   ├── __init__.py             # Exports VisionAgent, SkillLibrary, etc.
│   ├── vision_agent.py         # Main orchestrator (skill replay or discovery)
│   ├── skill_library.py        # Persistent skill storage (JSON + ChromaDB)
│   ├── skill_executor.py       # Fast skill replay — zero LLM calls
│   └── discovery_loop.py       # LLM vision loop for new/unknown tasks
│
├── ultron_data/                # Persistent data (gitignored)
│   ├── chroma_db/              # Vector database storage
│   ├── skills.json             # Learned skill definitions
│   └── screenshots/            # Captured screenshots
│
├── requirements.txt
├── setup.py
├── .env.example
└── .gitignore
```

---

## How Learning Works

Ultron gets smarter through a feedback-driven learning loop:

```
1. You ask a question
2. Ultron detects the domain (java, spring-boot, python, etc.)
3. Retrieves knowledge from ingested documents
4. Checks memory for past corrections and learned patterns
5. Generates an answer incorporating all context
6. Self-verifies the answer for quality
7. Records the interaction in memory
8. You provide feedback (good / bad / correction)
9. Over time, patterns are extracted from accumulated feedback
10. Next time, those patterns are applied automatically
```

**Example workflow:**

```bash
# Day 1: Ingest the Java handbook
ultron ingest java-handbook.pdf

# Ask about Java
ultron ask "How do I create an abstract class in Java?"

# The answer misses the constructor pattern
ultron feedback correct "Abstract classes can have constructors. Always include a protected constructor for subclasses."

# Day 2: Ingest Spring Boot docs
ultron ingest spring-boot-reference.pdf

# Ask about Spring Boot — Ultron now pulls from both Java knowledge
# AND the correction you gave earlier
ultron ask "How do I create a service class in Spring Boot?"

# Good answer! Reinforce it.
ultron feedback good

# Day 30: Check expertise
ultron memory expertise java         # → intermediate
ultron memory expertise spring-boot  # → beginner

# Trigger pattern extraction
ultron memory learn java             # Extracts patterns from your feedback history
```

The more you use Ultron in a domain and provide feedback, the better it gets. Corrections are the most valuable — they teach Ultron exactly what to do differently.

---

## Adding New Ingestors

To support a new file type, create a single file in `ingestors/`:

```python
# ingestors/excel_ingestor.py
from ultron.ingestors.base import BaseIngestor
from ultron.models import Document
from pathlib import Path

class ExcelIngestor(BaseIngestor):
    supported_types = [".xlsx", ".xls"]

    def can_handle(self, source: str) -> bool:
        return Path(source).suffix.lower() in self.supported_types

    def extract_text(self, source: str) -> list[Document]:
        # Your extraction logic here
        ...
```

That's it. The registry auto-discovers it. No other files need editing.

## Adding New Tools

Same pattern — create a file in `tools/`:

```python
# tools/notification_tool.py
from ultron.tools.base import BaseTool
from ultron.models import ToolResult

class NotificationTool(BaseTool):
    name = "notification"
    description = "Send desktop notifications"

    def execute(self, **kwargs) -> ToolResult:
        action = kwargs.get("action")
        if action == "send":
            # Your logic here
            ...

    def get_capabilities(self) -> list[str]:
        return ["send_notification", "clear_notifications"]
```

Auto-discovered. Immediately available via `ultron tools run notification send`.

---

## Configuration

All settings are controlled through environment variables (`.env` file) or `config.py` defaults:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `claude` | LLM backend: `claude`, `openai`, `ollama` |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | Model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model |
| `CHUNK_SIZE` | `500` | Tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per query |
| `OCR_ENABLED` | `true` | Enable OCR for images/scanned PDFs |
| `TOOLS_FAILSAFE` | `true` | PyAutoGUI failsafe (move to corner to abort) |

See `.env.example` for the full list.

---

## Offline Mode

Ultron can run fully offline:

1. Use local embeddings (default — `sentence-transformers`, no API key)
2. Use Ollama for LLM:
   ```bash
   # Install Ollama: https://ollama.ai
   ollama pull llama3

   # Set in .env
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=llama3
   ```
3. Ingest local files (no web URLs)

---

## Adding New Vision Agent Skills Programmatically

Use `VisionAgent.teach()` in your own code:

```python
from ultron.agent import VisionAgent

agent = VisionAgent()

skill_id = agent.teach(
    name="open_spotlight",
    description="open spotlight search on mac",
    domain="system",
    steps=[
        {
            "tool": "keyboard",
            "action": "hotkey",
            "params": {"keys": "cmd+space"},
            "wait_after_ms": 800,
            "checkpoint": True,
            "description": "Open Spotlight with Cmd+Space",
        },
    ],
)

# Run it
result = agent.run("open spotlight search on mac")
print(result.success, result.duration_ms)
```

---

## Vision Agent Architecture

```
ultron agent run "open linkedin in chrome"
         │
         ▼
  SkillLibrary.find_skill("open linkedin in chrome")
         │
    ┌────┴────────────────────────────────────┐
    │ Match found (score ≥ 0.72)?             │
    │                                         │
    ▼ YES                                     ▼ NO
SkillExecutor.execute(skill)           DiscoveryLoop.run(task)
  • substitutes {url} → linkedin.com     • takes screenshot
  • runs each ActionStep directly        • calls LLM vision → one action line
  • checkpoint screenshots only          • executes action
  • 0 LLM calls, ~1-2s                  • repeats until task complete
         │                               • LLM called only at checkpoints
         │                               • ~15-30s first time
         │                                        │
         └──────────┬──────────────────────────────┘
                    ▼
              VisionTaskResult
              (success, steps_taken, duration_ms, skill_used)
                    │
               if success + new skill:
                    ▼
          SkillLibrary.save_skill(new_skill)
          → future runs are instant (SkillExecutor path)
```

---

## License

MIT
