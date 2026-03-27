"""Screen calibration for accurate mouse coordinate mapping.

Problem
-------
Even after resizing the screenshot to the logical resolution there can be
residual mismatches between the pixel coordinates Claude reads from a
screenshot and the coordinates pyautogui expects for clicks.  This happens
with macOS display-scaling overrides, multi-monitor setups, or any
environment where the "logical" coordinate systems of the screenshot tool
and the input tool don't perfectly agree.

Solution (v2 — high-accuracy)
------------------------------
Previous:  3 collinear points + global linear fit  →  ~10-20 px error
Now:       9 points in a 3×3 grid
           3 averaged samples per target (smooths hand jitter)
           Per-cell bilinear interpolation (handles non-uniform distortion)

Calibration file: ultron_data/screen_calibration.json
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pyautogui
import tkinter as tk

logger = logging.getLogger(__name__)

# ── Layout ────────────────────────────────────────────────────────────────────
# 3×3 grid at these relative positions (fraction of logical screen size).
#
# Y starts at 7% so the TOP ROW sits inside the browser toolbar / menu bar area
# (~60-100px from top on a 1120px screen).  This is critical: with the old
# 20% start, the URL bar at ~8% was OUTSIDE the grid and got extrapolated,
# causing systematic click drift.
#
# X uses 10%/50%/90% to cover the full width including left/right edges.
GRID_X = [0.10, 0.50, 0.90]
GRID_Y = [0.07, 0.50, 0.93]
SAMPLES_PER_TARGET = 3          # averaged clicks per target

# ── Colours ──────────────────────────────────────────────────────────────────
BG         = "#0d1117"
BLUE       = "#58a6ff"
GREEN      = "#3fb950"
GREY       = "#8b949e"
TEXT       = "#e6edf3"
DIM        = "#8b949e"
WARN       = "#e3b341"
RED        = "#f85149"


# ── File helpers ─────────────────────────────────────────────────────────────

def _calibration_file() -> Path:
    from ultron.config import DATA_DIR
    return Path(DATA_DIR) / "screen_calibration.json"


def load_calibration() -> dict | None:
    """Load saved calibration, or None if not calibrated yet."""
    p = _calibration_file()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as e:
        logger.warning(f"Could not load calibration: {e}")
        return None


# ── Coordinate correction ─────────────────────────────────────────────────────

def apply_calibration(x: int, y: int, cal: dict | None) -> tuple[int, int]:
    """Convert screenshot coordinates → corrected pyautogui coordinates.

    For calibrations with a 3×3 grid (version=2) we use bilinear interpolation
    per grid cell.  For old 3-point linear calibrations we fall back to the
    original scale+offset formula.
    """
    if cal is None:
        return x, y

    if cal.get("version", 1) >= 2 and "grid" in cal:
        return _apply_bilinear(x, y, cal)

    # Legacy linear fallback
    cx = round(x * cal.get("scale_x", 1.0) + cal.get("offset_x", 0.0))
    cy = round(y * cal.get("scale_y", 1.0) + cal.get("offset_y", 0.0))
    w  = cal.get("logical_width",  pyautogui.size()[0])
    h  = cal.get("logical_height", pyautogui.size()[1])
    return max(0, min(cx, w - 1)), max(0, min(cy, h - 1))


def _apply_bilinear(x: int, y: int, cal: dict) -> tuple[int, int]:
    """Bilinear interpolation using the 3×3 calibration grid.

    The grid stores, for each node (row, col):
        expected_x, expected_y  – where the crosshair was drawn
        actual_x,   actual_y    – averaged pyautogui position on click

    We interpolate the *delta* (actual – expected) across the grid cells,
    then add it to the query coordinate.
    """
    grid   = cal["grid"]          # list of {row, col, ex, ey, ax, ay}
    lw     = cal["logical_width"]
    lh     = cal["logical_height"]
    n_cols = cal.get("grid_cols", 3)
    n_rows = cal.get("grid_rows", 3)

    # Build indexed lookup: node_map[(row, col)] = (ex, ey, ax, ay)
    node_map: dict[tuple, tuple] = {}
    for nd in grid:
        node_map[(nd["row"], nd["col"])] = (
            nd["ex"], nd["ey"], nd["ax"], nd["ay"]
        )

    # Grid boundary arrays (expected x/y positions of grid lines)
    xs = sorted(set(nd["ex"] for nd in grid))   # n_cols values
    ys = sorted(set(nd["ey"] for nd in grid))   # n_rows values

    # Find which cell (col_i, row_j) the query falls in
    col_i = _find_interval(x, xs)
    row_j = _find_interval(y, ys)

    # Bilinear interpolation within the cell
    x0, x1 = xs[col_i], xs[col_i + 1]
    y0, y1 = ys[row_j], ys[row_j + 1]

    # Normalised coords within cell  [0, 1]
    t = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
    u = (y - y0) / (y1 - y0) if y1 != y0 else 0.0

    # Deltas at the four corners
    def delta(row, col):
        nd = node_map[(row, col)]
        return nd[2] - nd[0], nd[3] - nd[1]   # (ax-ex, ay-ey)

    d00 = delta(row_j,     col_i)
    d10 = delta(row_j,     col_i + 1)
    d01 = delta(row_j + 1, col_i)
    d11 = delta(row_j + 1, col_i + 1)

    dx = (1-t)*(1-u)*d00[0] + t*(1-u)*d10[0] + (1-t)*u*d01[0] + t*u*d11[0]
    dy = (1-t)*(1-u)*d00[1] + t*(1-u)*d10[1] + (1-t)*u*d01[1] + t*u*d11[1]

    cx = max(0, min(round(x + dx), lw - 1))
    cy = max(0, min(round(y + dy), lh - 1))
    return cx, cy


def _find_interval(v: float, nodes: list) -> int:
    """Return index i such that nodes[i] <= v < nodes[i+1].

    Clamps to valid range so edge / out-of-bounds points use the nearest cell.
    """
    for i in range(len(nodes) - 2, -1, -1):
        if v >= nodes[i]:
            return i
    return 0


# ── Calibration window ────────────────────────────────────────────────────────

class CalibrationWindow:
    """Full-screen tkinter overlay – 9-target 3×3 grid, 3 averaged samples/target.

    Visual improvements over v1
    ───────────────────────────
    • 9 non-collinear points → proper cross-validation for the bilinear fit
    • 3 clicks per target averaged → cancels out hand jitter
    • Click-dot feedback → shows exactly where each sample landed
    • Sample consistency warning → turns yellow if clicks are spread >8 px
    • Residual quality report → per-node MAE after calibration
    """

    OUTER_R = 22    # outer circle radius
    INNER_R = 2     # inner dot (tiny – precision target)
    ARM_LEN = 50    # crosshair arm length outside the circle

    def __init__(self):
        self._lw, self._lh = pyautogui.size()

        # Build 9 targets in row-major order (top-left → bottom-right)
        self._targets: list[tuple[int, int]] = []
        self._target_grid: list[tuple[int, int]] = []   # (row, col) per target
        for ri, fy in enumerate(GRID_Y):
            for ci, fx in enumerate(GRID_X):
                self._targets.append((int(self._lw * fx), int(self._lh * fy)))
                self._target_grid.append((ri, ci))

        self._n = len(self._targets)            # 9
        self._current = 0                       # which target we're on
        self._sample_count = 0                  # samples so far for current target
        self._samples: list[list[tuple]] = [[] for _ in range(self._n)]  # raw clicks

        self._result: dict | None = None
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None

    # ── Public ───────────────────────────────────────────────────────────────

    def run(self) -> dict | None:
        """Block until calibration completes; return calibration dict or None."""
        self._root = tk.Tk()
        root = self._root
        root.title("Ultron Screen Calibration v2")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
        try:
            root.attributes("-alpha", 0.93)
        except tk.TclError:
            pass

        canvas = tk.Canvas(root, bg=BG, highlightthickness=0, cursor="crosshair")
        canvas.pack(fill="both", expand=True)
        self._canvas = canvas

        self._draw_ui()
        canvas.bind("<Button-1>", self._on_click)
        root.bind("<Escape>", lambda _: self._abort())

        root.update()
        root.lift()
        root.focus_force()
        root.mainloop()
        return self._result

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _draw_ui(self):
        c = self._canvas
        c.delete("all")
        w, h = self._lw, self._lh
        done = self._current >= self._n

        # ── Header position: move to bottom when active target is in top row ──
        # Top-row targets are at y ≈ 7% of screen height; header stays out of
        # the way so it doesn't obscure the crosshair.
        active_row = self._target_grid[self._current][0] if self._current < self._n else 99
        if active_row == 0 and not done:
            # Header at the bottom third of the screen
            hy = int(h * 0.82)
        else:
            hy = 44

        c.create_text(w // 2, hy, text="⚡ Ultron Screen Calibration",
                      fill=BLUE, font=("SF Pro Display", 22, "bold"), anchor="center")

        if done:
            subtitle = "All targets done — computing calibration…"
        else:
            target_no = self._current + 1
            subtitle = (
                f"Target {target_no} of {self._n}  —  "
                f"Click {self._sample_count + 1} of {SAMPLES_PER_TARGET}  "
                f"on the GREEN crosshair centre"
            )
        c.create_text(w // 2, hy + 40, text=subtitle,
                      fill=TEXT, font=("SF Pro Display", 14), anchor="center")
        c.create_text(w // 2, hy + 64,
                      text="Top-row targets are near the screen edge — click precisely  ·  Esc to cancel",
                      fill=DIM, font=("SF Pro Display", 11), anchor="center")

        # ── All 9 targets ──────────────────────────────────────────────
        for i, (tx, ty) in enumerate(self._targets):
            samples = self._samples[i]
            if i < self._current or (i == self._current and len(samples) >= SAMPLES_PER_TARGET):
                color = GREY; label = "✓"
            elif i == self._current:
                # consistency check: warn if spread > 8 px
                color = self._active_color(); label = str(i + 1)
            else:
                color = BLUE; label = str(i + 1)

            r  = self.OUTER_R
            ir = self.INNER_R
            al = self.ARM_LEN

            c.create_oval(tx-r, ty-r, tx+r, ty+r, outline=color, width=2)
            c.create_oval(tx-ir, ty-ir, tx+ir, ty+ir, fill=color, outline="")
            c.create_line(tx-al-r, ty, tx-r, ty, fill=color, width=1)
            c.create_line(tx+r, ty, tx+al+r, ty, fill=color, width=1)
            c.create_line(tx, ty-al-r, tx, ty-r, fill=color, width=1)
            c.create_line(tx, ty+r, tx, ty+al+r, fill=color, width=1)
            c.create_text(tx + r + 6, ty - r - 6, text=label,
                          fill=color, font=("SF Pro Mono", 10, "bold"), anchor="sw")

            # Draw sample dots for the current / completed target
            for sx, sy in samples:
                dot_r = 3
                c.create_oval(sx-dot_r, sy-dot_r, sx+dot_r, sy+dot_r,
                               fill=WARN, outline="")
                # Line from sample to target centre
                c.create_line(tx, ty, sx, sy, fill=WARN, width=1, dash=(3, 3))

        # ── Progress bar at bottom ─────────────────────────────────────
        completed = self._current + min(self._sample_count, SAMPLES_PER_TARGET) / SAMPLES_PER_TARGET
        bar_w = int(w * 0.6)
        bar_x = (w - bar_w) // 2
        bar_y = h - 36
        bar_h = 6
        c.create_rectangle(bar_x, bar_y, bar_x + bar_w, bar_y + bar_h,
                            fill="#21262d", outline="")
        filled = int(bar_w * completed / self._n)
        if filled > 0:
            c.create_rectangle(bar_x, bar_y, bar_x + filled, bar_y + bar_h,
                               fill=GREEN, outline="")
        c.create_text(w // 2, bar_y - 12,
                      text=f"{int(completed)}/{self._n} targets · {SAMPLES_PER_TARGET} clicks each",
                      fill=DIM, font=("SF Pro Mono", 10), anchor="center")

    def _active_color(self) -> str:
        """Green normally, yellow if sample spread is large."""
        samples = self._samples[self._current]
        if len(samples) < 2:
            return GREEN
        xs = [s[0] for s in samples]
        ys = [s[1] for s in samples]
        spread = max(max(xs) - min(xs), max(ys) - min(ys))
        return WARN if spread > 8 else GREEN

    # ── Click handler ────────────────────────────────────────────────────────

    def _on_click(self, _event):
        if self._current >= self._n:
            return

        # Read the actual cursor position (more reliable than tkinter event coords)
        time.sleep(0.04)
        ax, ay = pyautogui.position()

        self._samples[self._current].append((ax, ay))
        self._sample_count += 1

        logger.info(
            f"Target {self._current + 1}, sample {self._sample_count}: "
            f"expected={self._targets[self._current]}  actual=({ax},{ay})"
        )

        self._draw_ui()

        if self._sample_count >= SAMPLES_PER_TARGET:
            self._current += 1
            self._sample_count = 0
            if self._current >= self._n:
                self._finish()
            else:
                self._draw_ui()

    # ── Completion ───────────────────────────────────────────────────────────

    def _finish(self):
        self._draw_ui()
        self._result = self._compute_calibration()
        if self._root:
            self._root.after(1500, self._root.destroy)

    def _abort(self):
        self._result = None
        if self._root:
            self._root.destroy()

    # ── Calibration maths ────────────────────────────────────────────────────

    def _compute_calibration(self) -> dict:
        """Build the grid-based calibration structure.

        For each of the 9 grid nodes we average the SAMPLES_PER_TARGET click
        positions and store (expected, averaged_actual).  The residuals reported
        here are "how consistently did the user click" — true accuracy is the
        bilinear interpolation between nodes (which will be exact at the nodes
        and interpolated elsewhere).
        """
        n_cols = len(GRID_X)
        n_rows = len(GRID_Y)

        grid_nodes = []
        residuals_x, residuals_y = [], []

        for i in range(self._n):
            ex, ey = self._targets[i]
            row, col = self._target_grid[i]
            samples = self._samples[i]

            ax = sum(s[0] for s in samples) / len(samples)
            ay = sum(s[1] for s in samples) / len(samples)

            # Per-sample residual (spread) tells us click consistency
            for sx, sy in samples:
                residuals_x.append(abs(sx - ax))
                residuals_y.append(abs(sy - ay))

            grid_nodes.append({
                "row": row, "col": col,
                "ex": ex, "ey": ey,
                "ax": round(ax, 2), "ay": round(ay, 2),
            })

        mae_x = sum(residuals_x) / len(residuals_x) if residuals_x else 0.0
        mae_y = sum(residuals_y) / len(residuals_y) if residuals_y else 0.0

        cal = {
            "version": 2,
            "logical_width":  self._lw,
            "logical_height": self._lh,
            "grid_cols": n_cols,
            "grid_rows": n_rows,
            "grid": grid_nodes,
            "click_consistency_mae_x": round(mae_x, 2),
            "click_consistency_mae_y": round(mae_y, 2),
            "calibrated_at": datetime.now(timezone.utc).isoformat(),
        }
        logger.info(
            f"Calibration v2 complete: {self._n} nodes, "
            f"click consistency MAE=({mae_x:.1f},{mae_y:.1f})px"
        )
        return cal


# ── CLI entry point ───────────────────────────────────────────────────────────

def run_calibration() -> dict | None:
    """Launch calibration window (must be called from the main thread).

    Returns the saved calibration dict, or None if cancelled.
    """
    from ultron.config import DATA_DIR
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    window = CalibrationWindow()
    cal = window.run()

    if cal is None:
        logger.info("Calibration cancelled by user")
        return None

    p = _calibration_file()
    p.write_text(json.dumps(cal, indent=2))
    logger.info(f"Calibration v2 saved to {p}")
    return cal
