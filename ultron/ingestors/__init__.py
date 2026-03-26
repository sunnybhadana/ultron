import logging
from pathlib import Path
from ultron.ingestors.base import BaseIngestor

logger = logging.getLogger(__name__)


class IngestorRegistry:
    """Auto-discovers and manages all BaseIngestor subclasses."""

    _ingestors: dict[str, BaseIngestor] = {}
    _loaded = False

    @classmethod
    def _discover_ingestors(cls):
        """Auto-discover all BaseIngestor subclasses."""
        if cls._loaded:
            return

        # Import all ingestors to register them
        try:
            from ultron.ingestors.pdf_ingestor import PDFIngestor
            from ultron.ingestors.docx_ingestor import DOCXIngestor
            from ultron.ingestors.text_ingestor import TextIngestor
            from ultron.ingestors.web_ingestor import WebIngestor
            from ultron.ingestors.image_ingestor import ImageIngestor

            # Instantiate all ingestors
            for ingestor_class in [PDFIngestor, DOCXIngestor, TextIngestor, WebIngestor, ImageIngestor]:
                try:
                    ingestor = ingestor_class()
                    for file_type in ingestor.supported_types:
                        cls._ingestors[file_type] = ingestor
                    logger.info(f"Registered ingestor: {ingestor_class.__name__}")
                except Exception as e:
                    logger.warning(f"Failed to register {ingestor_class.__name__}: {e}")
        except ImportError as e:
            logger.error(f"Failed to import ingestors: {e}")

        cls._loaded = True

    @classmethod
    def get_ingestor(cls, source: str) -> BaseIngestor:
        """Find and return the appropriate ingestor for a given source."""
        cls._discover_ingestors()

        # Check by file extension or URL scheme
        source_lower = source.lower()

        # Check for URL
        if source_lower.startswith(('http://', 'https://')):
            if 'https://' in cls._ingestors or 'http://' in cls._ingestors:
                return cls._ingestors.get('https://', cls._ingestors.get('http://'))

        # Check for file extension
        for ext, ingestor in cls._ingestors.items():
            if ingestor.can_handle(source):
                return ingestor

        raise ValueError(f"No ingestor found for source: {source}")

    @classmethod
    def list_supported_types(cls) -> list[str]:
        """Return a list of all supported file types and schemes."""
        cls._discover_ingestors()
        return sorted(list(cls._ingestors.keys()))


__all__ = [
    'BaseIngestor',
    'IngestorRegistry',
    'PDFIngestor',
    'DOCXIngestor',
    'TextIngestor',
    'WebIngestor',
    'ImageIngestor',
]
