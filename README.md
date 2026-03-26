# Ultron — AI Knowledge Agent

Ultron is an AI-powered knowledge agent that ingests information from any source — files, web pages, images — stores it in a vector database, and answers questions with source citations. It also includes a full desktop automation toolkit for controlling your keyboard, mouse, screen, and windows programmatically.

```
Ingest → Parse → Chunk → Embed → Store → Query → Answer
```

## Features

**Knowledge Pipeline**
- Ingest PDFs, Word documents, text files, web pages, and images
- Automatic text extraction with OCR fallback for scanned documents
- Smart chunking that respects paragraph/sentence/heading boundaries
- Local vector embeddings (no API key needed) via sentence-transformers
- Persistent ChromaDB storage — your knowledge base survives restarts
- RAG-powered Q&A with source citations (document name, page number)
- Interactive chat mode for multi-turn conversations

**Desktop Automation Tools**
- Keyboard control — type text, press keys, hotkeys
- Mouse control — click, drag, scroll, get position
- Screen capture — screenshots, locate images on screen
- OCR — read text directly from your screen
- Window management — list, focus, resize, move, minimize/maximize windows
- Clipboard — copy, paste, clear

**Architecture**
- Plugin-based ingestors — add new file types by dropping one file
- Swappable components — change vector DB, embeddings, or LLM provider without touching other code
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
# Single question
ultron ask "What does the contract say about termination?"

# With specific collection and more context
ultron ask "Summarize the Q3 highlights" --collection quarterly --top-k 10

# Interactive chat
ultron chat
ultron chat --collection research-papers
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
├── models.py                   # Data models: Document, SearchResult, ToolResult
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
│   └── recursive_chunker.py    # Recursive + heading-aware chunking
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
│   └── query_pipeline.py       # RAG query orchestration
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
├── ultron_data/                # Persistent data (gitignored)
│   ├── chroma_db/              # Vector database storage
│   └── screenshots/            # Captured screenshots
│
├── requirements.txt
├── setup.py
├── .env.example
└── .gitignore
```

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

## License

MIT
