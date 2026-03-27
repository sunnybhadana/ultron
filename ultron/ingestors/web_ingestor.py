import logging
from datetime import datetime
from urllib.parse import urlparse

from ultron.models import Document
from ultron.ingestors.base import BaseIngestor

logger = logging.getLogger(__name__)


class WebIngestor(BaseIngestor):
    """Ingestor for web content using httpx, BeautifulSoup4, and trafilatura."""

    supported_types = ['https://', 'http://']

    def can_handle(self, source: str) -> bool:
        """Check if source is a URL."""
        source_lower = source.lower()
        return source_lower.startswith(('http://', 'https://'))

    def extract_text(self, source: str) -> list[Document]:
        """
        Extract text from web URL.
        Uses trafilatura for smart extraction, falls back to playwright if needed.
        Respects robots.txt.
        """
        documents = []

        # Check robots.txt
        if not self._check_robots_txt(source):
            logger.warning(f"robots.txt disallows fetching {source}")
            return documents

        try:
            # Try trafilatura first
            import trafilatura
            text, metadata = self._extract_with_trafilatura(source)

            if text and text.strip():
                metadata["source"] = source
                doc_obj = Document(text=text, metadata=metadata)
                documents.append(doc_obj)
                logger.info(f"Successfully extracted web content from {source}")
                return documents

            # Fallback to playwright if trafilatura didn't get content
            logger.debug("trafilatura extraction empty, trying playwright fallback")
            text, metadata = self._extract_with_playwright(source)

            if text and text.strip():
                metadata["source"] = source
                doc_obj = Document(text=text, metadata=metadata)
                documents.append(doc_obj)
                logger.info(f"Successfully extracted web content (playwright) from {source}")

        except Exception as e:
            logger.error(f"Failed to extract web content from {source}: {e}")

        return documents

    def _extract_with_trafilatura(self, source: str) -> tuple[str, dict]:
        """Extract content using trafilatura library."""
        text = ""
        metadata = {}

        try:
            import trafilatura
            import httpx

            # Fetch page
            try:
                response = httpx.get(source, follow_redirects=True, timeout=10.0)
                response.raise_for_status()
                html = response.text
            except Exception as e:
                logger.error(f"Failed to fetch {source}: {e}")
                return text, metadata

            # Extract content
            text = trafilatura.extract(html)

            # Extract metadata
            metadata = {
                'source_type': 'web',
                'url': source,
                'fetch_timestamp': datetime.utcnow().isoformat(),
            }

            # Try to get title and other metadata
            try:
                meta_obj = trafilatura.extract_metadata(html)
                if meta_obj:
                    if getattr(meta_obj, 'title', None):
                        metadata['title'] = meta_obj.title
                    if getattr(meta_obj, 'author', None):
                        metadata['author'] = meta_obj.author
                    if getattr(meta_obj, 'description', None):
                        metadata['description'] = meta_obj.description
            except Exception:
                pass

        except Exception as e:
            logger.debug(f"trafilatura extraction failed: {e}")

        return text or "", metadata

    def _extract_with_playwright(self, source: str) -> tuple[str, dict]:
        """Fallback extraction using playwright for dynamic content."""
        text = ""
        metadata = {
            'source_type': 'web',
            'url': source,
            'fetch_timestamp': datetime.utcnow().isoformat(),
            'extraction_method': 'playwright',
        }

        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            logger.warning("playwright not installed, skipping fallback")
            return text, metadata

        browser = None
        page = None

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(source, wait_until='networkidle', timeout=10000)

                # Extract text content
                text = page.evaluate('document.body.innerText')

                # Try to get title
                title = page.evaluate('document.title')
                if title:
                    metadata['title'] = title

        except Exception as e:
            logger.debug(f"playwright extraction failed: {e}")

        finally:
            if page:
                try:
                    page.close()
                except Exception:
                    pass
            if browser:
                try:
                    browser.close()
                except Exception:
                    pass

        return text or "", metadata

    def _check_robots_txt(self, source: str) -> bool:
        """Check if robots.txt allows fetching this URL."""
        try:
            from urllib.robotparser import RobotFileParser
            from urllib.parse import urlparse

            parsed = urlparse(source)
            base_url = f"{parsed.scheme}://{parsed.netloc}"
            robots_url = f"{base_url}/robots.txt"

            rp = RobotFileParser()
            rp.set_url(robots_url)

            try:
                rp.read()
                allowed = rp.can_fetch("*", source)
                if not allowed:
                    logger.warning(f"robots.txt disallows fetching {source}")
                return allowed
            except Exception as e:
                logger.debug(f"Could not check robots.txt at {robots_url}: {e}")
                # Assume allowed if we can't check
                return True

        except Exception as e:
            logger.debug(f"robots.txt check failed: {e}")
            return True
