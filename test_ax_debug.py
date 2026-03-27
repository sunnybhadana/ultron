#!/usr/bin/env python3
"""Step-by-step accessibility API diagnostic.

Run this while Chrome is open and frontmost:
  python test_ax_debug.py

Each step prints before AND after so you can see exactly where it crashes.
If a step causes a hard crash (no Python traceback), that's the failing operation.
"""

import sys, platform

print(f"Python {sys.version}")
print(f"Platform: {platform.system()} {platform.release()}")
print()

# ── Step 1: import atomacos ───────────────────────────────────────────────────
print("Step 1: importing atomacos...", end=" ", flush=True)
try:
    import atomacos
    print("OK")
except ImportError as e:
    print(f"FAILED — {e}")
    print("Fix: pip install atomacos")
    sys.exit(1)

# ── Step 2: check accessibility permission ────────────────────────────────────
print("Step 2: checking accessibility permission...", end=" ", flush=True)
try:
    import Quartz
    trusted = Quartz.AXIsProcessTrustedWithOptions(None)
    print(f"{'OK — granted' if trusted else 'NOT GRANTED'}")
    if not trusted:
        print()
        print("  ⚠ Accessibility permission is NOT granted.")
        print("  Fix: System Settings → Privacy & Security → Accessibility")
        print("  Add your terminal app (Terminal / iTerm2) to the list.")
        sys.exit(1)
except Exception as e:
    print(f"could not check ({e}) — continuing anyway")

# ── Step 3: get Chrome (preferred) or frontmost app ─────────────────────────
print("Step 3: getAppRefByBundleId('com.google.Chrome')...", end=" ", flush=True)
try:
    app = atomacos.getAppRefByBundleId("com.google.Chrome")
    title = getattr(app, "AXTitle", "?")
    print(f"OK — '{title}'")
except Exception as e:
    print(f"FAILED — {e}")
    sys.exit(1)

# ── Step 4: get root element ──────────────────────────────────────────────────
print("Step 4: app.AXChildren (top-level children)...", end=" ", flush=True)
try:
    children = getattr(app, "AXChildren", []) or []
    print(f"OK — {len(children)} top-level children")
except Exception as e:
    print(f"FAILED — {e}")
    sys.exit(1)

# ── Step 5: shallow walk (depth 2 only) ───────────────────────────────────────
print("Step 5: shallow AX walk (depth ≤ 2)...", end=" ", flush=True)
count = 0
try:
    def shallow_walk(el, depth=0):
        global count
        if depth > 2:
            return
        count += 1
        try:
            kids = getattr(el, "AXChildren", None) or []
            for k in kids:
                shallow_walk(k, depth + 1)
        except Exception:
            pass

    shallow_walk(app)
    print(f"OK — {count} elements at depth ≤ 2")
except Exception as e:
    print(f"FAILED at element {count} — {e}")

# ── Step 6: deeper walk (depth 5, max 500 elements) ──────────────────────────
print("Step 6: deeper AX walk (depth ≤ 5, cap 500)...", end=" ", flush=True)
count2 = 0
try:
    def capped_walk(el, depth=0):
        global count2
        if depth > 5 or count2 >= 500:
            return
        count2 += 1
        try:
            for attr in ("AXRole", "AXTitle", "AXDescription"):
                getattr(el, attr, None)
        except Exception:
            pass
        try:
            kids = getattr(el, "AXChildren", None) or []
            for k in kids:
                capped_walk(k, depth + 1)
        except Exception:
            pass

    capped_walk(app)
    print(f"OK — walked {count2} elements")
except Exception as e:
    print(f"FAILED at element {count2} — {e}")

# ── Step 7: deep walk (depth 12, cap 2000 elements) ──────────────────────────
print("Step 7: full AX walk (depth ≤ 12, cap 2000)...", end=" ", flush=True)
count3 = 0
try:
    def full_walk(el, depth=0):
        global count3
        if depth > 12 or count3 >= 2000:
            return
        count3 += 1
        try:
            for attr in ("AXRole", "AXTitle", "AXDescription"):
                getattr(el, attr, None)
        except Exception:
            pass
        try:
            kids = getattr(el, "AXChildren", None) or []
            for k in kids:
                full_walk(k, depth + 1)
        except Exception:
            pass

    full_walk(app)
    print(f"OK — walked {count3} elements")
except Exception as e:
    print(f"FAILED at element {count3} — {e}")

# ── Step 8: search for 'PHP' ──────────────────────────────────────────────────
print("Step 8: searching for element containing 'PHP'...", end=" ", flush=True)
found = []
try:
    def search_walk(el, depth=0):
        if depth > 12 or len(found) >= 5:
            return
        try:
            for attr in ("AXTitle", "AXDescription", "AXValue"):
                val = getattr(el, attr, None)
                if val and isinstance(val, str) and "php" in val.lower():
                    found.append((getattr(el, "AXRole", "?"), val[:60]))
                    break
        except Exception:
            pass
        try:
            kids = getattr(el, "AXChildren", None) or []
            for k in kids:
                search_walk(k, depth + 1)
        except Exception:
            pass

    search_walk(app)
    if found:
        print(f"OK — {len(found)} matches:")
        for role, text in found:
            print(f"   [{role}] {text!r}")
    else:
        print("OK — no matches (is Chrome showing w3schools?)")
except Exception as e:
    print(f"FAILED — {e}")

# ── Step 9: find AXWebArea (Chrome's page content container) ─────────────────
print("Step 9: searching for AXWebArea...", end=" ", flush=True)
web_area = None
try:
    def find_role(el, target_role, depth=0, max_depth=20):
        if depth > max_depth:
            return None
        try:
            if getattr(el, "AXRole", "") == target_role:
                return el
        except Exception:
            pass
        try:
            kids = getattr(el, "AXChildren", None) or []
            for k in kids:
                result = find_role(k, target_role, depth+1, max_depth)
                if result is not None:
                    return result
        except Exception:
            pass
        return None

    web_area = find_role(app, "AXWebArea")
    if web_area:
        desc = getattr(web_area, "AXDescription", None) or getattr(web_area, "AXTitle", None) or "?"
        print(f"OK — found AXWebArea: {desc!r}")
    else:
        print("NOT FOUND — Chrome may not be exposing web content")
        print("  Try: open a web page in Chrome, make sure it's fully loaded")
except Exception as e:
    print(f"FAILED — {e}")

# ── Step 10: walk within AXWebArea, count links ──────────────────────────────
print("Step 10: counting AXLink elements inside AXWebArea...", end=" ", flush=True)
if web_area is None:
    print("SKIPPED (no AXWebArea found)")
else:
    try:
        link_count = 0
        link_samples = []
        queue = [(web_area, 0)]
        visited = 0
        while queue and visited < 5000:
            el, d = queue.pop(0)
            visited += 1
            try:
                role = getattr(el, "AXRole", "")
                if role == "AXLink":
                    link_count += 1
                    if len(link_samples) < 8:
                        title = getattr(el, "AXTitle", None) or getattr(el, "AXDescription", None) or ""
                        link_samples.append(title[:50])
                kids = getattr(el, "AXChildren", None) or []
                for k in kids:
                    queue.append((k, d+1))
            except Exception:
                pass
        print(f"OK — {link_count} links found (walked {visited} nodes)")
        for s in link_samples:
            print(f"   AXLink: {s!r}")
    except Exception as e:
        print(f"FAILED — {e}")

# ── Step 11: look for 'PHP Introduction' specifically ────────────────────────
print("Step 11: searching for 'PHP Introduction' in web content...", end=" ", flush=True)
if web_area is None:
    print("SKIPPED")
else:
    try:
        matches = []
        queue = [(web_area, 0)]
        visited = 0
        while queue and visited < 5000:
            el, d = queue.pop(0)
            visited += 1
            try:
                for attr in ("AXTitle", "AXDescription", "AXValue"):
                    val = getattr(el, attr, None)
                    if val and "php introduction" in str(val).lower():
                        role = getattr(el, "AXRole", "?")
                        matches.append(f"[{role}] {str(val)[:60]!r}")
                        break
                kids = getattr(el, "AXChildren", None) or []
                for k in kids:
                    queue.append((k, d+1))
            except Exception:
                pass
        if matches:
            print(f"OK — {len(matches)} matches:")
            for m in matches[:5]:
                print(f"   {m}")
        else:
            print(f"not found (searched {visited} nodes)")
    except Exception as e:
        print(f"FAILED — {e}")

print()
print("All steps complete — accessibility is working.")
