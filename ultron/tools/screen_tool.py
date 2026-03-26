"""Screen capture and analysis tool using PyAutoGUI and Pillow."""

import logging
from pathlib import Path
from datetime import datetime
import pyautogui
from PIL import Image
from ultron.models import ToolResult, ScreenRegion
from ultron.config import UltronConfig
from ultron.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Configure pyautogui
pyautogui.FAILSAFE = UltronConfig.TOOLS_FAILSAFE
pyautogui.PAUSE = UltronConfig.TOOLS_DEFAULT_DELAY


class ScreenTool(BaseTool):
    """Screen capture and analysis using pyautogui and Pillow."""

    name = "screen"
    description = "Capture screenshots, get screen size, locate images, and analyze pixel colors"

    def __init__(self):
        """Initialize screen tool."""
        self.screenshot_dir = Path(UltronConfig.TOOLS_SCREENSHOT_DIR)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

    def screenshot(self, region: tuple = None, save_path: str = None) -> ToolResult:
        """Capture screen or region and optionally save to disk."""
        try:
            if region:
                x, y, width, height = region
                logger.info(f"Capturing screen region: ({x}, {y}, {width}, {height})")
                screenshot = pyautogui.screenshot(region=(x, y, width, height))
            else:
                logger.info("Capturing full screen")
                screenshot = pyautogui.screenshot()

            # Save to file if path not provided
            if save_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = self.screenshot_dir / f"screenshot_{timestamp}.png"
            else:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)

            screenshot.save(str(save_path))
            logger.info(f"Screenshot saved to {save_path}")
            return ToolResult(
                success=True,
                output=str(save_path),
                metadata={"size": screenshot.size},
            )
        except Exception as e:
            logger.error(f"Error taking screenshot: {e}")
            return ToolResult(success=False, error=str(e))

    def get_screen_size(self) -> ToolResult:
        """Get screen dimensions."""
        try:
            width, height = pyautogui.size()
            logger.info(f"Screen size: {width}x{height}")
            return ToolResult(
                success=True,
                output={"width": width, "height": height},
            )
        except Exception as e:
            logger.error(f"Error getting screen size: {e}")
            return ToolResult(success=False, error=str(e))

    def locate_on_screen(self, image_path: str, confidence: float = 0.8) -> ToolResult:
        """Find an image on screen and return its region."""
        try:
            logger.info(f"Locating image on screen: {image_path} (confidence={confidence})")
            location = pyautogui.locateOnScreen(image_path, confidence=confidence)
            if location:
                x, y, width, height = location
                region = ScreenRegion(x=x, y=y, width=width, height=height)
                logger.info(f"Found image at {region}")
                return ToolResult(
                    success=True,
                    output={
                        "x": region.x,
                        "y": region.y,
                        "width": region.width,
                        "height": region.height,
                        "center": region.center,
                    },
                )
            else:
                logger.info(f"Image not found on screen: {image_path}")
                return ToolResult(success=False, error="Image not found on screen")
        except Exception as e:
            logger.error(f"Error locating image: {e}")
            return ToolResult(success=False, error=str(e))

    def locate_all_on_screen(self, image_path: str, confidence: float = 0.8) -> ToolResult:
        """Find all occurrences of an image on screen."""
        try:
            logger.info(f"Locating all occurrences of image: {image_path} (confidence={confidence})")
            locations = list(pyautogui.locateAllOnScreen(image_path, confidence=confidence))
            regions = []
            for location in locations:
                x, y, width, height = location
                region = ScreenRegion(x=x, y=y, width=width, height=height)
                regions.append({
                    "x": region.x,
                    "y": region.y,
                    "width": region.width,
                    "height": region.height,
                    "center": region.center,
                })
            logger.info(f"Found {len(regions)} occurrences of image")
            return ToolResult(success=True, output=regions)
        except Exception as e:
            logger.error(f"Error locating all images: {e}")
            return ToolResult(success=False, error=str(e))

    def get_pixel_color(self, x: int, y: int) -> ToolResult:
        """Get RGB color of pixel at position."""
        try:
            logger.info(f"Getting pixel color at ({x}, {y})")
            pixel = pyautogui.pixel(x, y)
            logger.info(f"Pixel color at ({x}, {y}): RGB{pixel}")
            return ToolResult(
                success=True,
                output={"r": pixel[0], "g": pixel[1], "b": pixel[2]},
            )
        except Exception as e:
            logger.error(f"Error getting pixel color: {e}")
            return ToolResult(success=False, error=str(e))

    def get_capabilities(self) -> list[str]:
        """Return list of capabilities."""
        return [
            "screenshot",
            "get_screen_size",
            "locate_on_screen",
            "locate_all_on_screen",
            "get_pixel_color",
        ]

    def execute(self, **kwargs) -> ToolResult:
        """Execute screen action based on 'action' parameter."""
        action = kwargs.pop("action", None)

        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter")

        try:
            if action == "screenshot":
                region = kwargs.get("region")
                save_path = kwargs.get("save_path")
                return self.screenshot(region, save_path)

            elif action == "get_screen_size":
                return self.get_screen_size()

            elif action == "locate_on_screen":
                image_path = kwargs.get("image_path")
                confidence = kwargs.get("confidence", 0.8)
                return self.locate_on_screen(image_path, confidence)

            elif action == "locate_all_on_screen":
                image_path = kwargs.get("image_path")
                confidence = kwargs.get("confidence", 0.8)
                return self.locate_all_on_screen(image_path, confidence)

            elif action == "get_pixel_color":
                x = kwargs.get("x")
                y = kwargs.get("y")
                return self.get_pixel_color(x, y)

            else:
                return ToolResult(success=False, error=f"Unknown action: {action}")

        except Exception as e:
            logger.error(f"Error executing screen action {action}: {e}")
            return ToolResult(success=False, error=str(e))
