"""OCR tool using Tesseract and Pillow."""

import logging
import pyautogui
import pytesseract
from PIL import Image, ImageEnhance
from ultron.models import ToolResult, ScreenRegion
from ultron.config import UltronConfig
from ultron.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Configure pyautogui
pyautogui.FAILSAFE = UltronConfig.TOOLS_FAILSAFE
pyautogui.PAUSE = UltronConfig.TOOLS_DEFAULT_DELAY


class OCRTool(BaseTool):
    """Read text from screen using pytesseract and Pillow."""

    name = "ocr"
    description = "Extract text from screen using OCR (Optical Character Recognition)"

    def __init__(self):
        """Initialize OCR tool."""
        self.language = UltronConfig.OCR_LANGUAGE

    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """Pre-process image for better OCR accuracy."""
        try:
            # Convert to grayscale
            image = image.convert("L")

            # Increase contrast
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)

            # Increase sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(2.0)

            return image
        except Exception as e:
            logger.warning(f"Error preprocessing image: {e}")
            return image

    def read_screen(self, region: tuple = None) -> ToolResult:
        """OCR the entire screen or a specific region."""
        try:
            if region:
                x, y, width, height = region
                logger.info(f"Reading text from screen region: ({x}, {y}, {width}, {height})")
                screenshot = pyautogui.screenshot(region=(x, y, width, height))
            else:
                logger.info("Reading text from entire screen")
                screenshot = pyautogui.screenshot()

            # Pre-process for better accuracy
            processed = self._preprocess_image(screenshot)

            # Extract text
            text = pytesseract.image_to_string(
                processed,
                lang=self.language,
            )

            logger.info(f"Extracted {len(text)} characters from screen")
            return ToolResult(success=True, output=text)
        except Exception as e:
            logger.error(f"Error reading screen text: {e}")
            return ToolResult(success=False, error=str(e))

    def read_region(self, x: int, y: int, width: int, height: int) -> ToolResult:
        """OCR a specific region of the screen."""
        try:
            logger.info(f"Reading text from region: ({x}, {y}, {width}, {height})")
            return self.read_screen(region=(x, y, width, height))
        except Exception as e:
            logger.error(f"Error reading region: {e}")
            return ToolResult(success=False, error=str(e))

    def find_text_on_screen(self, text: str) -> ToolResult:
        """Find all locations of text on screen using OCR."""
        try:
            logger.info(f"Finding text on screen: '{text}'")

            # Get full screen screenshot
            screenshot = pyautogui.screenshot()
            processed = self._preprocess_image(screenshot)

            # Get detailed data including bounding boxes
            data = pytesseract.image_to_data(
                processed,
                lang=self.language,
                output_type=pytesseract.Output.DICT,
            )

            # Find matches
            matches = []
            for i, word in enumerate(data["text"]):
                if text.lower() in word.lower():
                    x = data["left"][i]
                    y = data["top"][i]
                    width = data["width"][i]
                    height = data["height"][i]
                    region = ScreenRegion(x=x, y=y, width=width, height=height)
                    matches.append({
                        "text": word,
                        "x": region.x,
                        "y": region.y,
                        "width": region.width,
                        "height": region.height,
                        "center": region.center,
                        "confidence": data.get("conf", [0])[i],
                    })

            logger.info(f"Found {len(matches)} matches for '{text}'")
            return ToolResult(success=True, output=matches)
        except Exception as e:
            logger.error(f"Error finding text: {e}")
            return ToolResult(success=False, error=str(e))

    def get_capabilities(self) -> list[str]:
        """Return list of capabilities."""
        return [
            "read_screen",
            "read_region",
            "find_text_on_screen",
        ]

    def execute(self, **kwargs) -> ToolResult:
        """Execute OCR action based on 'action' parameter."""
        action = kwargs.pop("action", None)

        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter")

        try:
            if action == "read_screen":
                region = kwargs.get("region")
                return self.read_screen(region)

            elif action == "read_region":
                x = kwargs.get("x")
                y = kwargs.get("y")
                width = kwargs.get("width")
                height = kwargs.get("height")
                return self.read_region(x, y, width, height)

            elif action == "find_text_on_screen":
                text = kwargs.get("text", "")
                return self.find_text_on_screen(text)

            else:
                return ToolResult(success=False, error=f"Unknown action: {action}")

        except Exception as e:
            logger.error(f"Error executing OCR action {action}: {e}")
            return ToolResult(success=False, error=str(e))
