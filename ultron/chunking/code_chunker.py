"""Code-aware chunker — splits source code while preserving logical structure.

Single Responsibility: Chunks code keeping functions, classes, and methods intact.
Liskov Substitution: Fully substitutable for BaseChunker in any pipeline.
Open/Closed: New language support via _LANGUAGE_PATTERNS without modifying core logic.
"""

import logging
import re
from typing import Optional

from ultron.chunking.base import BaseChunker
from ultron.config import UltronConfig
from ultron.models import Document

logger = logging.getLogger(__name__)


# ── Language-specific patterns for detecting code boundaries ──────
_LANGUAGE_PATTERNS: dict[str, dict] = {
    "java": {
        "extensions": [".java"],
        "class_pattern": re.compile(
            r"^(?:public\s+|private\s+|protected\s+)?(?:abstract\s+|final\s+)?"
            r"(?:class|interface|enum|record)\s+\w+",
            re.MULTILINE,
        ),
        "method_pattern": re.compile(
            r"^[ \t]*(?:public|private|protected|static|\s)+[\w<>\[\],\s]+\s+\w+\s*\(",
            re.MULTILINE,
        ),
        "block_open": "{",
        "block_close": "}",
        "comment_single": "//",
        "comment_multi_open": "/*",
        "comment_multi_close": "*/",
        "import_pattern": re.compile(r"^import\s+", re.MULTILINE),
        "package_pattern": re.compile(r"^package\s+", re.MULTILINE),
    },
    "python": {
        "extensions": [".py"],
        "class_pattern": re.compile(r"^class\s+\w+", re.MULTILINE),
        "method_pattern": re.compile(
            r"^[ \t]*(?:async\s+)?def\s+\w+\s*\(", re.MULTILINE
        ),
        "block_open": ":",
        "block_close": None,  # Python uses indentation
        "comment_single": "#",
        "comment_multi_open": '"""',
        "comment_multi_close": '"""',
        "import_pattern": re.compile(r"^(?:import|from)\s+", re.MULTILINE),
        "decorator_pattern": re.compile(r"^[ \t]*@\w+", re.MULTILINE),
    },
    "javascript": {
        "extensions": [".js", ".jsx", ".ts", ".tsx", ".mjs"],
        "class_pattern": re.compile(
            r"^(?:export\s+)?(?:default\s+)?class\s+\w+", re.MULTILINE
        ),
        "method_pattern": re.compile(
            r"^[ \t]*(?:export\s+)?(?:async\s+)?(?:function\s+\w+|"
            r"(?:const|let|var)\s+\w+\s*=\s*(?:async\s+)?(?:\(|function))",
            re.MULTILINE,
        ),
        "block_open": "{",
        "block_close": "}",
        "comment_single": "//",
        "comment_multi_open": "/*",
        "comment_multi_close": "*/",
        "import_pattern": re.compile(r"^(?:import|const\s+\w+\s*=\s*require)", re.MULTILINE),
    },
    "go": {
        "extensions": [".go"],
        "class_pattern": re.compile(r"^type\s+\w+\s+struct", re.MULTILINE),
        "method_pattern": re.compile(r"^func\s+", re.MULTILINE),
        "block_open": "{",
        "block_close": "}",
        "comment_single": "//",
        "comment_multi_open": "/*",
        "comment_multi_close": "*/",
        "import_pattern": re.compile(r"^import\s+", re.MULTILINE),
        "package_pattern": re.compile(r"^package\s+", re.MULTILINE),
    },
    "rust": {
        "extensions": [".rs"],
        "class_pattern": re.compile(
            r"^(?:pub\s+)?(?:struct|enum|trait|impl)\s+", re.MULTILINE
        ),
        "method_pattern": re.compile(
            r"^[ \t]*(?:pub\s+)?(?:async\s+)?fn\s+\w+", re.MULTILINE
        ),
        "block_open": "{",
        "block_close": "}",
        "comment_single": "//",
        "comment_multi_open": "/*",
        "comment_multi_close": "*/",
        "import_pattern": re.compile(r"^use\s+", re.MULTILINE),
    },
}


class CodeChunker(BaseChunker):
    """Splits source code into chunks while preserving logical structure.

    Strategy:
    1. Detect the programming language from file extension or content
    2. Split at class/function boundaries first (never split mid-function)
    3. If a single function exceeds chunk_size, split at logical sub-boundaries
    4. Preserve imports/package declarations as a shared preamble
    5. Add structural metadata (class name, method name, language)
    """

    def __init__(
        self,
        chunk_size: int = UltronConfig.CODE_CHUNK_SIZE,
        chunk_overlap: int = UltronConfig.CODE_CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(
            f"CodeChunker initialized: chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        """Split code documents into chunks preserving structure.

        Args:
            documents: List of Document objects containing source code.

        Returns:
            List of chunked Document objects with code-aware metadata.
        """
        all_chunks = []
        for doc in documents:
            language = self._detect_language(doc)
            chunks = self._chunk_code(doc, language)
            all_chunks.extend(chunks)
            logger.debug(
                f"Chunked {doc.source} ({language or 'unknown'}) → "
                f"{len(chunks)} chunks"
            )
        logger.info(f"Total code chunks created: {len(all_chunks)}")
        return all_chunks

    def _detect_language(self, doc: Document) -> Optional[str]:
        """Detect programming language from file extension or content.

        Args:
            doc: The document to analyze.

        Returns:
            Language key (e.g., 'java', 'python') or None.
        """
        source = doc.source.lower()

        # Check file extension
        for lang, patterns in _LANGUAGE_PATTERNS.items():
            for ext in patterns["extensions"]:
                if source.endswith(ext):
                    return lang

        # Fall back to content analysis
        text = doc.text[:2000]
        scores = {}
        for lang, patterns in _LANGUAGE_PATTERNS.items():
            score = 0
            if patterns["class_pattern"].search(text):
                score += 2
            if patterns["method_pattern"].search(text):
                score += 2
            if patterns["import_pattern"].search(text):
                score += 1
            if score > 0:
                scores[lang] = score

        if scores:
            return max(scores, key=scores.get)
        return None

    def _chunk_code(self, doc: Document, language: Optional[str]) -> list[Document]:
        """Chunk a single code document.

        Args:
            doc: The code document.
            language: Detected language or None.

        Returns:
            List of chunked documents.
        """
        if not language or language not in _LANGUAGE_PATTERNS:
            # Fall back to basic splitting for unknown languages
            return self._basic_code_split(doc)

        patterns = _LANGUAGE_PATTERNS[language]
        text = doc.text
        lines = text.split("\n")

        # Extract preamble (imports, package declarations)
        preamble_lines, body_start = self._extract_preamble(lines, patterns)
        preamble = "\n".join(preamble_lines)

        # Find all top-level blocks (classes, functions)
        blocks = self._find_code_blocks(lines, body_start, patterns)

        if not blocks:
            return self._basic_code_split(doc)

        # Create chunks from blocks
        chunks = []
        for block in blocks:
            block_text = "\n".join(lines[block["start"]:block["end"] + 1])

            # If block fits in one chunk, keep it whole
            if len(block_text) <= self.chunk_size:
                chunk_text = f"{preamble}\n\n{block_text}" if preamble else block_text
                metadata = doc.metadata.copy()
                metadata.update({
                    "chunk_index": len(chunks),
                    "language": language,
                    "block_type": block["type"],
                    "block_name": block.get("name", ""),
                    "content_type": "code",
                })
                chunks.append(Document(text=chunk_text, metadata=metadata))
            else:
                # Large block — split into sub-chunks at method boundaries
                sub_chunks = self._split_large_block(
                    lines, block, preamble, patterns, doc.metadata, language
                )
                for sc in sub_chunks:
                    sc.metadata["chunk_index"] = len(chunks)
                    chunks.append(sc)

        # Handle any remaining code not in blocks
        covered = set()
        for block in blocks:
            covered.update(range(block["start"], block["end"] + 1))

        remaining_lines = [
            lines[i] for i in range(body_start, len(lines))
            if i not in covered and lines[i].strip()
        ]
        if remaining_lines:
            remaining_text = "\n".join(remaining_lines)
            if remaining_text.strip():
                metadata = doc.metadata.copy()
                metadata.update({
                    "chunk_index": len(chunks),
                    "language": language,
                    "block_type": "module_level",
                    "content_type": "code",
                })
                chunks.append(Document(text=remaining_text, metadata=metadata))

        # Set total_chunks
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def _extract_preamble(
        self, lines: list[str], patterns: dict
    ) -> tuple[list[str], int]:
        """Extract import/package lines from the top of a file.

        Args:
            lines: All lines of the file.
            patterns: Language-specific patterns.

        Returns:
            Tuple of (preamble_lines, body_start_index).
        """
        preamble = []
        body_start = 0
        import_pat = patterns.get("import_pattern")
        package_pat = patterns.get("package_pattern")

        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith(patterns.get("comment_single", "#")):
                preamble.append(line)
                body_start = i + 1
                continue
            if import_pat and import_pat.match(stripped):
                preamble.append(line)
                body_start = i + 1
                continue
            if package_pat and package_pat.match(stripped):
                preamble.append(line)
                body_start = i + 1
                continue
            break

        return preamble, body_start

    def _find_code_blocks(
        self, lines: list[str], start: int, patterns: dict
    ) -> list[dict]:
        """Find top-level code blocks (classes, functions).

        Args:
            lines: All lines of the file.
            start: Line index to start searching from.
            patterns: Language-specific patterns.

        Returns:
            List of dicts with 'start', 'end', 'type', 'name' keys.
        """
        blocks = []
        class_pat = patterns["class_pattern"]
        method_pat = patterns["method_pattern"]
        block_open = patterns.get("block_open", "{")
        block_close = patterns.get("block_close", "}")

        i = start
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Check for class/struct definition
            is_class = class_pat.match(stripped)
            is_method = not is_class and method_pat.match(stripped)

            if is_class or is_method:
                block_type = "class" if is_class else "function"
                # Extract name
                name = self._extract_block_name(stripped)
                # Find end of block
                if block_close:
                    end = self._find_brace_block_end(lines, i, block_open, block_close)
                else:
                    end = self._find_indentation_block_end(lines, i)

                blocks.append({
                    "start": i,
                    "end": end,
                    "type": block_type,
                    "name": name,
                })
                i = end + 1
            else:
                i += 1

        return blocks

    def _extract_block_name(self, line: str) -> str:
        """Extract the name of a class/function from its declaration line."""
        # Try to find the identifier after keywords
        keywords = [
            "class ", "interface ", "enum ", "struct ", "trait ", "impl ",
            "def ", "func ", "fn ", "function ", "record ",
        ]
        for kw in keywords:
            if kw in line.lower():
                idx = line.lower().index(kw) + len(kw)
                rest = line[idx:].strip()
                name = re.match(r"(\w+)", rest)
                if name:
                    return name.group(1)
        return ""

    def _find_brace_block_end(
        self, lines: list[str], start: int, open_char: str, close_char: str
    ) -> int:
        """Find the end of a brace-delimited block.

        Args:
            lines: All lines.
            start: Starting line index.
            open_char: Opening brace character.
            close_char: Closing brace character.

        Returns:
            Line index of the closing brace.
        """
        depth = 0
        found_open = False

        for i in range(start, len(lines)):
            for char in lines[i]:
                if char == open_char:
                    depth += 1
                    found_open = True
                elif char == close_char:
                    depth -= 1
                    if found_open and depth == 0:
                        return i

        return len(lines) - 1

    def _find_indentation_block_end(self, lines: list[str], start: int) -> int:
        """Find the end of an indentation-based block (Python).

        Args:
            lines: All lines.
            start: Starting line index.

        Returns:
            Line index of the last line in the block.
        """
        if start >= len(lines):
            return start

        # Find the indentation of the definition line
        base_indent = len(lines[start]) - len(lines[start].lstrip())

        # Find the first line that's indented at the body level
        body_indent = None
        end = start

        for i in range(start + 1, len(lines)):
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                continue

            current_indent = len(line) - len(line.lstrip())

            if body_indent is None and current_indent > base_indent:
                body_indent = current_indent

            if body_indent is not None:
                if current_indent <= base_indent and stripped:
                    return end
                end = i

        return end

    def _split_large_block(
        self,
        lines: list[str],
        block: dict,
        preamble: str,
        patterns: dict,
        base_metadata: dict,
        language: str,
    ) -> list[Document]:
        """Split a large code block into smaller chunks at method boundaries.

        Args:
            lines: All file lines.
            block: Block info dict.
            preamble: File preamble text.
            patterns: Language patterns.
            base_metadata: Base metadata to inherit.
            language: Programming language.

        Returns:
            List of sub-chunk Documents.
        """
        block_lines = lines[block["start"]:block["end"] + 1]
        block_text = "\n".join(block_lines)

        # Try to split at method/function boundaries within the block
        method_pat = patterns["method_pattern"]
        sub_blocks = []
        current_start = 0

        for i, line in enumerate(block_lines):
            if i == 0:
                continue
            if method_pat.match(line.strip()):
                if current_start < i:
                    sub_blocks.append((current_start, i - 1))
                current_start = i

        if current_start < len(block_lines):
            sub_blocks.append((current_start, len(block_lines) - 1))

        # Create documents from sub-blocks
        chunks = []
        for sub_start, sub_end in sub_blocks:
            text = "\n".join(block_lines[sub_start:sub_end + 1])
            if preamble:
                text = f"{preamble}\n\n{text}"

            metadata = base_metadata.copy()
            metadata.update({
                "language": language,
                "block_type": block["type"],
                "block_name": block.get("name", ""),
                "content_type": "code",
            })
            chunks.append(Document(text=text, metadata=metadata))

        return chunks if chunks else [Document(text=block_text, metadata=base_metadata.copy())]

    def _basic_code_split(self, doc: Document) -> list[Document]:
        """Fallback: split code at blank line boundaries.

        Args:
            doc: The code document.

        Returns:
            List of chunked documents.
        """
        text = doc.text
        # Split on double newlines (blank lines between blocks)
        sections = re.split(r"\n\n+", text)

        chunks = []
        current_chunk = ""

        for section in sections:
            if len(current_chunk) + len(section) + 2 <= self.chunk_size:
                current_chunk += section + "\n\n"
            else:
                if current_chunk.strip():
                    metadata = doc.metadata.copy()
                    metadata.update({
                        "chunk_index": len(chunks),
                        "content_type": "code",
                    })
                    chunks.append(Document(text=current_chunk.strip(), metadata=metadata))
                current_chunk = section + "\n\n"

        if current_chunk.strip():
            metadata = doc.metadata.copy()
            metadata.update({
                "chunk_index": len(chunks),
                "content_type": "code",
            })
            chunks.append(Document(text=current_chunk.strip(), metadata=metadata))

        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks
