import logging
from pathlib import Path

from ultron.models import Document
from ultron.ingestors.base import BaseIngestor

logger = logging.getLogger(__name__)


class DOCXIngestor(BaseIngestor):
    """Ingestor for DOCX and DOC files using python-docx."""

    supported_types = ['.docx', '.doc']

    def can_handle(self, source: str) -> bool:
        """Check if source is a DOCX or DOC file."""
        source_lower = source.lower()
        return source_lower.endswith(('.docx', '.doc'))

    def extract_text(self, source: str) -> list[Document]:
        """
        Extract text from DOCX file.
        Extracts paragraphs and tables.
        Captures heading hierarchy in metadata.
        """
        documents = []

        try:
            from docx import Document as DocxDocument
        except ImportError:
            logger.error("python-docx not installed, cannot extract DOCX")
            return documents

        try:
            doc = DocxDocument(source)

            # Extract title from core properties
            title = self._extract_title(doc)

            # Collect all text content
            text_content = []
            heading_hierarchy = []
            current_heading = None

            for para in doc.paragraphs:
                if not para.text.strip():
                    continue

                # Capture heading hierarchy
                if para.style and 'Heading' in para.style.name:
                    level = self._extract_heading_level(para.style.name)
                    current_heading = {'level': level, 'text': para.text}
                    heading_hierarchy.append(current_heading)

                text_content.append(para.text)

            # Extract table content
            for table in doc.tables:
                table_text = self._extract_table_text(table)
                if table_text:
                    text_content.append(table_text)

            # Combine all text
            full_text = '\n\n'.join(text_content)

            if full_text.strip():
                metadata = {
                    'source_type': 'docx',
                    'title': title,
                    'file_path': str(source),
                    'heading_hierarchy': heading_hierarchy,
                    'num_paragraphs': len([p for p in doc.paragraphs if p.text.strip()]),
                    'num_tables': len(doc.tables),
                }

                doc_obj = Document(
                    content=full_text,
                    metadata=metadata,
                    source=source,
                )
                documents.append(doc_obj)

                logger.info(f"Successfully extracted DOCX: {source}")

        except Exception as e:
            logger.error(f"Failed to extract DOCX: {e}")

        return documents

    def _extract_title(self, doc) -> str:
        """Extract document title from core properties."""
        try:
            if doc.core_properties.title:
                return doc.core_properties.title
        except Exception as e:
            logger.debug(f"Failed to extract title from properties: {e}")
        return "Untitled Document"

    def _extract_heading_level(self, style_name: str) -> int:
        """Extract heading level from style name (e.g., 'Heading 1' -> 1)."""
        try:
            parts = style_name.split()
            if parts[-1].isdigit():
                return int(parts[-1])
        except Exception:
            pass
        return 0

    def _extract_table_text(self, table) -> str:
        """Extract text from table, row by row."""
        rows_text = []

        try:
            for row in table.rows:
                cell_texts = [cell.text.strip() for cell in row.cells]
                row_text = ' | '.join(cell_texts)
                if row_text.strip():
                    rows_text.append(row_text)

            if rows_text:
                return '\n'.join(rows_text)
        except Exception as e:
            logger.debug(f"Failed to extract table text: {e}")

        return ""
