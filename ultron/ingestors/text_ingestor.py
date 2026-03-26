import logging
import json
from pathlib import Path

from ultron.models import Document
from ultron.ingestors.base import BaseIngestor

logger = logging.getLogger(__name__)


class TextIngestor(BaseIngestor):
    """Ingestor for text-based files: .txt, .md, .rst, .log, .json, .yaml, .yml, .xml, .csv"""

    supported_types = ['.txt', '.md', '.rst', '.log', '.json', '.yaml', '.yml', '.xml', '.csv']

    def can_handle(self, source: str) -> bool:
        """Check if source is a supported text-based file."""
        source_lower = source.lower()
        return any(source_lower.endswith(ext) for ext in self.supported_types)

    def extract_text(self, source: str) -> list[Document]:
        """
        Extract text from various text-based file formats.
        Handles encoding detection, structured format parsing, etc.
        """
        documents = []

        try:
            file_extension = Path(source).suffix.lower()

            if file_extension == '.json':
                documents = self._extract_json(source)
            elif file_extension in ['.yaml', '.yml']:
                documents = self._extract_yaml(source)
            elif file_extension == '.csv':
                documents = self._extract_csv(source)
            elif file_extension == '.md':
                documents = self._extract_markdown(source)
            else:
                # Generic text extraction with encoding detection
                documents = self._extract_generic_text(source, file_extension)

        except Exception as e:
            logger.error(f"Failed to extract text from {source}: {e}")

        return documents

    def _extract_generic_text(self, source: str, file_extension: str) -> list[Document]:
        """Extract text from generic text files with encoding detection."""
        try:
            import chardet
        except ImportError:
            logger.warning("chardet not installed, trying UTF-8")
            chardet = None

        documents = []

        try:
            # Detect encoding
            encoding = 'utf-8'
            if chardet:
                with open(source, 'rb') as f:
                    raw_data = f.read()
                    detected = chardet.detect(raw_data)
                    if detected and detected.get('encoding'):
                        encoding = detected['encoding']
                        logger.debug(f"Detected encoding for {source}: {encoding}")

            # Read file
            with open(source, 'r', encoding=encoding, errors='replace') as f:
                content = f.read()

            if content.strip():
                metadata = {
                    'source_type': 'text',
                    'file_type': file_extension,
                    'file_path': str(source),
                    'encoding': encoding,
                }

                doc_obj = Document(
                    content=content,
                    metadata=metadata,
                    source=source,
                )
                documents.append(doc_obj)
                logger.info(f"Successfully extracted text from {source}")

        except Exception as e:
            logger.error(f"Failed to extract text from {source}: {e}")

        return documents

    def _extract_json(self, source: str) -> list[Document]:
        """Extract JSON file, pretty-printing nested structures."""
        documents = []

        try:
            with open(source, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Pretty-print JSON
            pretty_json = json.dumps(data, indent=2)

            metadata = {
                'source_type': 'json',
                'file_path': str(source),
            }

            doc_obj = Document(
                content=pretty_json,
                metadata=metadata,
                source=source,
            )
            documents.append(doc_obj)
            logger.info(f"Successfully extracted JSON from {source}")

        except Exception as e:
            logger.error(f"Failed to extract JSON from {source}: {e}")

        return documents

    def _extract_yaml(self, source: str) -> list[Document]:
        """Extract YAML file, pretty-printing nested structures."""
        documents = []

        try:
            import yaml
        except ImportError:
            logger.warning("PyYAML not installed, trying to extract as plain text")
            return self._extract_generic_text(source, '.yaml')

        try:
            with open(source, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)

            if data is None:
                # Empty file
                return documents

            # Convert to readable format
            yaml_str = yaml.dump(data, default_flow_style=False, sort_keys=False)

            metadata = {
                'source_type': 'yaml',
                'file_path': str(source),
            }

            doc_obj = Document(
                content=yaml_str,
                metadata=metadata,
                source=source,
            )
            documents.append(doc_obj)
            logger.info(f"Successfully extracted YAML from {source}")

        except Exception as e:
            logger.error(f"Failed to extract YAML from {source}: {e}")

        return documents

    def _extract_csv(self, source: str) -> list[Document]:
        """Extract CSV file, converting rows to readable text."""
        documents = []

        try:
            import csv
        except ImportError:
            logger.error("csv module not available")
            return documents

        try:
            rows_text = []

            with open(source, 'r', encoding='utf-8', errors='replace') as f:
                reader = csv.DictReader(f)

                if reader.fieldnames:
                    # Extract as structured rows
                    for row in reader:
                        row_text = ' | '.join(f"{k}: {v}" for k, v in row.items() if v)
                        if row_text.strip():
                            rows_text.append(row_text)

                    if rows_text:
                        full_text = '\n'.join(rows_text)

                        metadata = {
                            'source_type': 'csv',
                            'file_path': str(source),
                            'num_rows': len(rows_text),
                            'columns': list(reader.fieldnames),
                        }

                        doc_obj = Document(
                            content=full_text,
                            metadata=metadata,
                            source=source,
                        )
                        documents.append(doc_obj)
                        logger.info(f"Successfully extracted CSV from {source}")

        except Exception as e:
            logger.error(f"Failed to extract CSV from {source}: {e}")

        return documents

    def _extract_markdown(self, source: str) -> list[Document]:
        """Extract Markdown file, optionally stripping syntax."""
        documents = []

        try:
            with open(source, 'r', encoding='utf-8') as f:
                content = f.read()

            # Option: strip markdown syntax (configurable via metadata)
            # For now, keep raw content
            stripped_content = self._strip_markdown_syntax(content)

            metadata = {
                'source_type': 'markdown',
                'file_path': str(source),
                'has_stripped_syntax': True,
            }

            doc_obj = Document(
                content=stripped_content,
                metadata=metadata,
                source=source,
            )
            documents.append(doc_obj)
            logger.info(f"Successfully extracted Markdown from {source}")

        except Exception as e:
            logger.error(f"Failed to extract Markdown from {source}: {e}")

        return documents

    def _strip_markdown_syntax(self, content: str) -> str:
        """Strip markdown syntax from content."""
        import re

        # Remove markdown links [text](url) -> text
        content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)

        # Remove markdown bold **text** -> text
        content = re.sub(r'\*\*([^\*]+)\*\*', r'\1', content)

        # Remove markdown italic *text* -> text
        content = re.sub(r'\*([^\*]+)\*', r'\1', content)

        # Remove markdown code blocks
        content = re.sub(r'```[\s\S]*?```', '', content)

        # Remove inline code `text` -> text
        content = re.sub(r'`([^`]+)`', r'\1', content)

        # Remove headers ## text -> text
        content = re.sub(r'^#+\s+', '', content, flags=re.MULTILINE)

        # Remove horizontal rules
        content = re.sub(r'^---+$', '', content, flags=re.MULTILINE)

        return content.strip()
