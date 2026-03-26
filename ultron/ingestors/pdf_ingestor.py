import logging
from pathlib import Path
from typing import Optional

from ultron.models import Document
from ultron.ingestors.base import BaseIngestor

logger = logging.getLogger(__name__)


class PDFIngestor(BaseIngestor):
    """Ingestor for PDF files using PyMuPDF (fitz) as primary, pdfplumber as fallback."""

    supported_types = ['.pdf']

    def can_handle(self, source: str) -> bool:
        """Check if source is a PDF file."""
        return source.lower().endswith('.pdf')

    def extract_text(self, source: str) -> list[Document]:
        """
        Extract text from PDF file, page by page.
        Preserves page numbers in metadata.
        Falls back to pdfplumber if PyMuPDF fails.
        Tries OCR for scanned PDFs.
        """
        documents = []

        try:
            import fitz
        except ImportError:
            logger.warning("PyMuPDF (fitz) not installed, trying pdfplumber fallback")
            return self._extract_with_pdfplumber(source)

        try:
            doc = fitz.open(source)
            title = self._extract_title(doc)

            for page_num, page in enumerate(doc, 1):
                text = page.get_text()

                # If page is mostly empty, try OCR
                if not text.strip():
                    text = self._try_ocr(page, source, page_num)

                if text.strip():
                    metadata = {
                        'source_type': 'pdf',
                        'page_number': page_num,
                        'total_pages': len(doc),
                        'title': title,
                        'file_path': str(source),
                    }
                    doc_obj = Document(
                        content=text,
                        metadata=metadata,
                        source=source,
                    )
                    documents.append(doc_obj)

            doc.close()
            logger.info(f"Successfully extracted {len(documents)} pages from PDF: {source}")

        except Exception as e:
            logger.error(f"Failed to extract PDF with PyMuPDF: {e}")
            logger.info("Trying pdfplumber fallback")
            documents = self._extract_with_pdfplumber(source)

        return documents

    def _extract_title(self, doc) -> str:
        """Extract document title from PDF metadata."""
        try:
            metadata = doc.metadata
            if metadata and 'title' in metadata and metadata['title']:
                return metadata['title']
        except Exception as e:
            logger.debug(f"Failed to extract title from metadata: {e}")
        return "Untitled PDF"

    def _try_ocr(self, page, source: str, page_num: int) -> str:
        """Try OCR using pytesseract for scanned PDFs."""
        try:
            import pytesseract
            from PIL import Image
            import io

            # Render page to image
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better OCR
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            # Preprocess: grayscale, threshold
            img = img.convert('L')

            # Apply threshold for better OCR
            img = img.point(lambda x: 0 if x < 128 else 255, '1')

            text = pytesseract.image_to_string(img)
            logger.debug(f"OCR extracted text from page {page_num} of {source}")
            return text

        except Exception as e:
            logger.debug(f"OCR failed for page {page_num}: {e}")
            return ""

    def _extract_with_pdfplumber(self, source: str) -> list[Document]:
        """Fallback extraction using pdfplumber."""
        documents = []

        try:
            import pdfplumber
        except ImportError:
            logger.error("pdfplumber not installed, cannot extract PDF")
            return documents

        try:
            with pdfplumber.open(source) as pdf:
                title = self._extract_pdfplumber_title(pdf)

                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text() or ""

                    if text.strip():
                        metadata = {
                            'source_type': 'pdf',
                            'page_number': page_num,
                            'total_pages': len(pdf.pages),
                            'title': title,
                            'file_path': str(source),
                            'extraction_method': 'pdfplumber',
                        }
                        doc_obj = Document(
                            content=text,
                            metadata=metadata,
                            source=source,
                        )
                        documents.append(doc_obj)

                logger.info(f"Successfully extracted {len(documents)} pages from PDF (pdfplumber): {source}")

        except Exception as e:
            logger.error(f"Failed to extract PDF with pdfplumber: {e}")

        return documents

    def _extract_pdfplumber_title(self, pdf) -> str:
        """Extract title from pdfplumber PDF object."""
        try:
            if pdf.metadata and 'Title' in pdf.metadata:
                return pdf.metadata['Title']
        except Exception as e:
            logger.debug(f"Failed to extract title from pdfplumber metadata: {e}")
        return "Untitled PDF"
