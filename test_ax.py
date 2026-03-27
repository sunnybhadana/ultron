"""Quick smoke test for atomacos + Accessibility permission.

Run with:
    python test_ax.py

Expected output (if permission granted + Chrome is open):
    ✓ atomacos imported
    ✓ Frontmost app: Google Chrome
    ✓ Found N interactive elements
    First 10 elements:
      AXButton  Close    (74, 20)  18×18
      AXButton  Minimise (93, 20)  18×18
      ...
    ✓ Search test: found 'address bar' at (cx, cy)
"""

import sys

# ── 1. Import ─────────────────────────────────────────────────────
try:
    import atomacos
    print("✓ atomacos imported")
except ImportError:
    print("✗ atomacos not installed. Run: pip install atomacos")
    sys.exit(1)

# ── 2. Frontmost app ─────────────────────────────────────────────
try:
    app = atomacos.getFrontmostApp()
    name = getattr(app, "AXTitle", "unknown")
    print(f"✓ Frontmost app: {name}")
except Exception as e:
    print(f"✗ Could not get frontmost app: {e}")
    print("  → Grant Accessibility permission:")
    print("    System Settings → Privacy & Security → Accessibility → add Terminal")
    sys.exit(1)

# ── 3. Walk the AX tree ───────────────────────────────────────────
def get_frame(el):
    try:
        pos  = el.AXPosition
        size = el.AXSize
        try:    x, y, w, h = int(pos.x), int(pos.y), int(size.width), int(size.height)
        except: x, y, w, h = int(pos[0]), int(pos[1]), int(size[0]), int(size[1])
        return x, y, w, h
    except:
        return None

def walk(el, depth=0, max_depth=8):
    if depth > max_depth: return
    yield el
    try:
        for child in (el.AXChildren or []):
            yield from walk(child, depth+1, max_depth)
    except: pass

INTERACTIVE = {"AXButton","AXLink","AXTextField","AXSearchField","AXCheckbox",
               "AXRadioButton","AXPopUpButton","AXMenuItem","AXTab"}

elements = []
try:
    for el in walk(app):
        frame = get_frame(el)
        if frame is None: continue
        try:
            role  = getattr(el, "AXRole",  "") or ""
            title = getattr(el, "AXTitle", "") or getattr(el, "AXDescription", "") or ""
        except: continue
        if role in INTERACTIVE and title:
            elements.append((role, title, frame))
    print(f"✓ Found {len(elements)} interactive elements")
except Exception as e:
    print(f"✗ AX tree walk failed: {e}")
    sys.exit(1)

print("\nFirst 15 elements:")
for role, title, (x,y,w,h) in elements[:15]:
    print(f"  {role:<22} {title[:40]:<42} ({x},{y})  {w}×{h}")

# ── 4. Search for address bar ─────────────────────────────────────
print("\nSearching for 'address bar' or URL field...")
url_keywords = {"address", "url", "location", "search", "omnibox"}
for role, title, (x,y,w,h) in elements:
    tl = title.lower()
    if any(k in tl for k in url_keywords) or role in {"AXTextField","AXSearchField"}:
        cx, cy = x + w//2, y + h//2
        print(f"  → {role} '{title}' centre=({cx},{cy})")
        break
else:
    print("  (none found by keyword — try looking at the full list above)")

print("\n✓ Accessibility API is working correctly!")
