#!/usr/bin/env python3
"""Validate OmniParser screenshot-resolution fix and OCR pre-processing.

Run while Chrome is showing w3schools PHP page:
    python test_vision_fix.py

Tests:
  1. Screenshot dimensions (physical vs logical)
  2. OmniParser on logical-resolution screenshot
  3. OCR pre-processing on a tiny synthetic crop
  4. Full vision_find query for 'PHP Introduction'
"""
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s  %(message)s"
)
logger = logging.getLogger("test_vision_fix")

# ── Test 1: Screenshot resolution ────────────────────────────────────────────

print("\n── Test 1: Screenshot resolution ────────────────────────────")
try:
    import pyautogui
    logical_w, logical_h = pyautogui.size()
    print(f"  pyautogui.size() = {logical_w}×{logical_h}  (logical/click space)")

    from ultron.tools.screen_tool import ScreenTool
    screen = ScreenTool()
    result = screen.screenshot()
    assert result.success, f"Screenshot failed: {result.error}"

    from PIL import Image as PILImage
    raw = PILImage.open(result.output)
    print(f"  raw screenshot   = {raw.width}×{raw.height}  (physical pixels)")

    if raw.width != logical_w or raw.height != logical_h:
        print(f"  ⚠  Retina display detected — scaling {raw.width}×{raw.height} → {logical_w}×{logical_h}")
        img_logical = raw.resize((logical_w, logical_h), PILImage.LANCZOS)
    else:
        img_logical = raw
        print("  ✓  Screenshot already at logical resolution (no Retina scaling needed)")

    print(f"  ✓  Logical screenshot ready: {img_logical.width}×{img_logical.height}")
except Exception as e:
    print(f"  FAILED: {e}")
    sys.exit(1)

# ── Test 2: OCR pre-processing on synthetic text ──────────────────────────────

print("\n── Test 2: OCR pre-processing ───────────────────────────────")
try:
    from PIL import Image as PILImage, ImageDraw, ImageFont
    import io

    # Synthesise a tiny 120×18 px image with "PHP Introduction"
    synthetic = PILImage.new("RGB", (120, 18), color=(240, 240, 240))
    draw = ImageDraw.Draw(synthetic)
    draw.text((2, 2), "PHP Introduction", fill=(30, 30, 30))

    # Save / display dimensions
    print(f"  Synthetic crop size: {synthetic.width}×{synthetic.height} px")

    from ultron.vision.omniparser_provider import OmniParserProvider
    provider = OmniParserProvider()

    processed = provider._preprocess_for_ocr(synthetic)
    print(f"  After pre-processing: {processed.width}×{processed.height} px  (mode={processed.mode})")

    try:
        import pytesseract
        text = pytesseract.image_to_string(processed, config="--psm 7 --oem 3").strip()
        text_clean = "".join(c for c in text if c.isprintable()).strip()
        print(f"  pytesseract output: {text_clean!r}")
        if "php" in text_clean.lower():
            print("  ✓  pytesseract can read 'PHP' from pre-processed crop")
        else:
            print("  ⚠  pytesseract missed 'PHP' — check tesseract installation")
    except ImportError:
        print("  ⚠  pytesseract not installed — OCR fallback will use easyocr only")
    except Exception as e:
        print(f"  pytesseract error: {e}")

except Exception as e:
    print(f"  FAILED: {e}")

# ── Test 3: OmniParser on logical screenshot ─────────────────────────────────

print("\n── Test 3: OmniParser detect on logical screenshot ──────────")
try:
    from ultron.vision.omniparser_provider import OmniParserProvider
    provider = OmniParserProvider()

    if not provider.is_available():
        print(f"  ⚠  OmniParser unavailable: {provider.availability_message()}")
        sys.exit(0)

    print(f"  Running OmniParser on {img_logical.width}×{img_logical.height} image...")
    elements = provider.find_elements(img_logical)
    print(f"  Found {len(elements)} elements")

    non_empty = [el for el in elements if not el.label.startswith("element_")]
    print(f"  Non-empty labels: {len(non_empty)}/{len(elements)}")
    for el in non_empty[:15]:
        print(f"    [{el.role:8s}] conf={el.confidence:.2f}  '{el.label}'")

    php_matches = [el for el in elements if "php" in el.label.lower()]
    if php_matches:
        print(f"\n  ✓  Found {len(php_matches)} element(s) containing 'PHP':")
        for el in php_matches:
            print(f"    {el}")
    else:
        print("\n  ⚠  No element labelled with 'PHP' found")
        if not non_empty:
            print("  ✗  ALL labels are empty — OCR pre-processing did not help")
            print("     Check: is Chrome showing w3schools? Is pytesseract installed?")

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# ── Test 4: Full vision_find query ───────────────────────────────────────────

print("\n── Test 4: ClaudeVisionProvider standalone ──────────────────")
try:
    from ultron.vision.claude_provider import ClaudeVisionProvider
    cp = ClaudeVisionProvider()
    print(f"  is_available: {cp.is_available()}")
    if not cp.is_available():
        print(f"  {cp.availability_message()}")
    else:
        print(f"  Querying Claude for 'PHP Introduction' on screenshot...")
        result = cp.find_element(img_logical, "PHP Introduction")
        if result.success and result.element:
            el = result.element
            cx, cy = el.centre
            print(f"  ✓  Found! [{el.role}] '{el.label}' at centre=({cx},{cy})")
        else:
            print(f"  ✗  Not found: {result.error}")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

print("\n── Test 5: VisionService (full provider chain) ──────────────")
try:
    from ultron.vision import VisionService
    svc = VisionService()
    print(f"  {svc.status()}")

    if not svc.is_any_available():
        print("  ⚠  No vision providers available")
    else:
        result = svc.find_element(img_logical, "PHP Introduction")
        if result.success and result.element:
            el = result.element
            cx, cy = el.centre
            print(f"  ✓  Found via {el.provider}! [{el.role}] '{el.label}' at ({cx},{cy})")
        else:
            print(f"  ✗  Not found: {result.error}")

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

print("\n─────────────────────────────────────────────────────────────")
print("Test complete.")
