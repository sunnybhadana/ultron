from abc import ABC, abstractmethod
from ultron.models import Document


class BaseIngestor(ABC):
    supported_types: list[str]

    @abstractmethod
    def can_handle(self, source: str) -> bool:
        """Check if this ingestor can handle the given source."""
        pass

    @abstractmethod
    def extract_text(self, source: str) -> list[Document]:
        """Extract text from source and return list of Document objects."""
        pass
