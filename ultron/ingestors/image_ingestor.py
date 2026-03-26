import logging
from pathlib import Path

from ultron.models import Document
from ultron.ingestors.base import BaseIngestor

logger = logging.getLogger(__name__)


class ImageIngestor(BaseIngestor):
    """Ingestor for image files using pytesseract + Pillow for OCR."""

    supported_types = ['.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.webp']

    def can_handle(self, source: str) -> bool:
        """Check if source is a supported image file."""
        source_lower = source.lower()
        return any(source_lower.endswith(ext) for ext in self.supported_types)

    def extract_text(self, source: str) -> list[Document]:
        """
        Extract text from image using OCR.
        Pre-processes image for better OCR.
        Stores image dimensions and OCR confidence in metadata.
        """
        documents = []

        try:
            from PIL import Image
            import pytesseract
        except ImportError:
            logger.error("Pillow or pytesseract not installed, cannot extract image")
            return documents

        try:
            # Open image
            img = Image.open(source)

            # Get image dimensions
            width, height = img.size

            # Preprocess image
            processed_img = self._preprocess_image(img)

            # Extract text using OCR
            text = pytesseract.image_to_string(processed_img)

            # Get OCR data for confidence metrics
            ocr_data = pytesseract.image_to_data(processed_img, output_type=pytesseract.Output.DICT)
            confidence = self._calculate_ocr_confidence(ocr_data)

            if text.strip():
                metadata = {
                    'source_type': 'image',
                    'file_path': str(source),
                    'image_width': width,
                    'image_height': height,
                    'ocr_confidence': confidence,
                    'ocr_method': 'tesseract',
                }

                doc_obj = Document(
                    content=text,
                    metadata=metadata,
                    source=source,
                )
                documents.append(doc_obj)
                logger.info(f"Successfully extracted text from image: {source} (confidence: {confidence:.2f})")

            else:
                logger.warning(f"No text extracted from image: {source}")

        except Exception as e:
            logger.error(f"Failed to extract text from image {source}: {e}")

        return documents

    def _preprocess_image(self, img) -> 'Image':
        """
        Preprocess image for better OCR:
        - Convert to grayscale
        - Apply threshold for better contrast
        """
        try:
            from PIL import ImageEnhance

            # Convert to grayscale
            img = img.convert('L')

            # Increase contrast
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(2.0)

            # Apply threshold
            img = img.point(lambda x: 0 if x < 128 else 255, '1')

            return img

        except Exception as e:
            logger.debug(f"Preprocessing failed, using original image: {e}")
            # Return grayscale at minimum
            return img.convert('L') if img.mode != 'L' else img

    def _calculate_ocr_confidence(self, ocr_data: dict) -> float:
        """
        Calculate average OCR confidence from pytesseract data.
        Confidence is returned as percentage (0-100).
        """
        try:
            confidences = []

            for conf in ocr_data.get('conf', []):
                # pytesseract returns -1 for words not found
                if conf >= 0:
                    confidences.append(conf)

            if confidences:
                avg_confidence = sum(confidences) / len(confidences)
                return avg_confidence / 100.0  # Normalize to 0-1
            else:
                return 0.0

        except Exception as e:
            logger.debug(f"Failed to calculate OCR confidence: {e}")
            return 0.0
