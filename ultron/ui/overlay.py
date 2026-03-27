"""Floating progress overlay for the Ultron Orchestrator.

A small always-on-top HUD that shows live step-by-step progress
while the orchestrator controls the desktop — so you can watch
what Ultron is doing without staring at the terminal.

Architecture
------------
The orchestrator runs in a background daemon thread.
tkinter MUST run on the main thread (macOS requirement).
A thread-safe queue bridges the two: orchestrator pushes
step dicts, the overlay's `after()` poll loop pops them.

Usage
-----
    from ultron.ui.overlay import ProgressOverlay

    overlay = ProgressOverlay(goal="open Chrome and search python")
    overlay.run_blocking(orchestrator_fn, arg1, arg2, ...)
    # returns when orchestrator_fn finishes
"""

import queue
import threading
import tkinter as tk
from typing import Callable

# ── Colour palette ─────────────────────────────────────────────────
BG          = "#0d1117"   # near-black background
BG_CARD     = "#161b22"   # slightly lighter card
BORDER      = "#30363d"   # subtle border
ACCENT      = "#58a6ff"   # blue accent (goal text, title)
TEXT        = "#e6edf3"   # primary text
TEXT_DIM    = "#8b949e"   # secondary / dim text
GREEN       = "#3fb950"   # success / done
RED         = "#f85149"   # error
ORANGE      = "#d29922"   # in-progress
YELLOW      = "#e3b341"   # screenshot / neutral

# Tool → colour mapping for the step log
_TOOL_COLORS = {
    "screenshot":        YELLOW,
    "mouse_click":       ACCENT,
    "mouse_double_click": ACCENT,
    "mouse_move":        ACCENT,
    "keyboard_type":     "#a5d6ff",
    "keyboard_hotkey":   "#a5d6ff",
    "keyboard_press":    "#a5d6ff",
    "wait":              TEXT_DIM,
    "rag_query":         "#bc8cff",
    "ingest_source":     "#bc8cff",
    "read_file":         "#79c0ff",
    "write_file":        "#79c0ff",
    "task_complete":     GREEN,
}

# Short labels shown in the "current action" badge
_TOOL_LABELS = {
    "screenshot":        "📷 Looking at screen",
    "mouse_click":       "🖱  Clicking",
    "mouse_double_click": "🖱  Double-clicking",
    "mouse_move":        "🖱  Moving mouse",
    "keyboard_type":     "⌨️  Typing",
    "keyboard_hotkey":   "⌨️  Shortcut",
    "keyboard_press":    "⌨️  Key press",
    "wait":              "⏳ Waiting",
    "rag_query":         "🔍 Searching knowledge base",
    "ingest_source":     "📥 Ingesting source",
    "read_file":         "📖 Reading file",
    "write_file":        "💾 Writing file",
    "task_complete":     "✅ Done",
}


class ProgressOverlay:
    """Thread-safe floating HUD for Ultron's orchestrator progress.

    The caller runs the orchestrator in a background thread via
    `run_blocking()`. The overlay lives on the main thread and
    updates every 80 ms from a queue.
    """

    OVERLAY_WIDTH  = 370
    OVERLAY_HEIGHT = 480
    MARGIN         = 20   # px from screen edge
    MAX_LOG_LINES  = 12   # visible step history

    def __init__(self, goal: str, max_steps: int = 30):
        self._goal      = goal
        self._max_steps = max_steps
        self._queue: queue.Queue = queue.Queue()
        self._step_count = 0
        self._done       = False
        self._result_holder: dict = {}

        # UI references (set during _build)
        self._root: tk.Tk | None = None
        self._lbl_current: tk.Label | None = None
        self._lbl_counter: tk.Label | None = None
        self._lbl_status:  tk.Label | None = None
        self._log_frame:   tk.Frame | None = None
        self._log_labels:  list[tk.Label] = []

        # Drag support
        self._drag_x = 0
        self._drag_y = 0

    # ── Public API ─────────────────────────────────────────────────

    def push_step(self, step: dict):
        """Called from any thread when a tool step completes."""
        self._queue.put(("step", step))

    def push_done(self, success: bool, summary: str):
        """Called from any thread when the orchestrator finishes."""
        self._queue.put(("done", {"success": success, "summary": summary}))

    def run_blocking(self, target: Callable, *args, **kwargs):
        """Run `target(*args, **kwargs)` in a thread; show overlay on main thread.

        Blocks until both the target function and the overlay window finish.
        The overlay auto-closes ~2 s after the orchestrator finishes.
        """
        def _worker():
            try:
                result = target(*args, **kwargs)
                self._result_holder["result"] = result
                self.push_done(result.success, result.summary)
            except Exception as exc:
                self._result_holder["error"] = exc
                self.push_done(False, str(exc))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        self._run_ui()   # blocks on main thread
        t.join(timeout=5)

    def get_result(self):
        """Return the orchestrator result after run_blocking() completes."""
        if "error" in self._result_holder:
            raise self._result_holder["error"]
        return self._result_holder.get("result")

    # ── UI construction ────────────────────────────────────────────

    def _run_ui(self):
        root = tk.Tk()
        self._root = root

        # ── Window chrome ──────────────────────────────────────────
        root.title("Ultron")
        root.configure(bg=BG)
        root.resizable(False, False)

        # Always on top — works on macOS and Windows
        root.attributes("-topmost", True)

        # Slight transparency (0 = invisible, 1 = opaque)
        try:
            root.attributes("-alpha", 0.95)
        except tk.TclError:
            pass  # not supported on all platforms

        # Position: top-right corner, clear of notch / menu bar
        # winfo_screenwidth() returns 0 before the window is mapped;
        # call update_idletasks first so we get real dimensions.
        root.update_idletasks()
        sw = root.winfo_screenwidth()
        if sw == 0:
            sw = 1440  # sensible fallback for macOS default resolution
        x = sw - self.OVERLAY_WIDTH - self.MARGIN
        y = self.MARGIN + 30   # below macOS menu bar
        root.geometry(f"{self.OVERLAY_WIDTH}x{self.OVERLAY_HEIGHT}+{x}+{y}")

        # Make draggable
        root.bind("<ButtonPress-1>",   self._on_drag_start)
        root.bind("<B1-Motion>",       self._on_drag_move)

        self._build_ui(root)

        # Force the window to actually appear on macOS.
        # Without these calls the window may sit behind other windows
        # or never render until the event loop has a chance to run.
        root.update()
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)   # re-assert after lift

        root.after(80, self._poll)
        root.mainloop()

    def _build_ui(self, root: tk.Tk):
        """Construct all widgets."""
        pad = dict(padx=12, pady=4)

        # ── Title bar ──────────────────────────────────────────────
        title_bar = tk.Frame(root, bg=BG_CARD, height=36)
        title_bar.pack(fill="x")
        title_bar.bind("<ButtonPress-1>", self._on_drag_start)
        title_bar.bind("<B1-Motion>",     self._on_drag_move)

        tk.Label(
            title_bar, text="⚡ Ultron", fg=ACCENT, bg=BG_CARD,
            font=("SF Pro Display", 13, "bold"),
        ).pack(side="left", padx=10, pady=6)

        close_btn = tk.Label(
            title_bar, text="✕", fg=TEXT_DIM, bg=BG_CARD,
            font=("SF Pro Display", 12), cursor="hand2",
        )
        close_btn.pack(side="right", padx=10, pady=6)
        close_btn.bind("<Button-1>", lambda _: root.destroy())

        # ── Goal strip ─────────────────────────────────────────────
        goal_text = self._goal if len(self._goal) <= 52 else self._goal[:49] + "…"
        tk.Label(
            root, text=f"Goal: {goal_text}",
            fg=TEXT_DIM, bg=BG,
            font=("SF Pro Display", 10),
            wraplength=self.OVERLAY_WIDTH - 24,
            justify="left",
        ).pack(fill="x", **pad)

        tk.Frame(root, bg=BORDER, height=1).pack(fill="x", padx=12, pady=2)

        # ── Current action badge ───────────────────────────────────
        self._lbl_current = tk.Label(
            root, text="⏳ Starting…",
            fg=ORANGE, bg=BG,
            font=("SF Pro Display", 12, "bold"),
            anchor="w",
        )
        self._lbl_current.pack(fill="x", padx=12, pady=(6, 2))

        # ── Step counter ───────────────────────────────────────────
        self._lbl_counter = tk.Label(
            root, text=f"Step 0 / {self._max_steps}",
            fg=TEXT_DIM, bg=BG,
            font=("SF Pro Display", 10),
            anchor="w",
        )
        self._lbl_counter.pack(fill="x", padx=12, pady=(0, 4))

        # ── Progress bar (canvas-based) ────────────────────────────
        self._progress_canvas = tk.Canvas(
            root, bg=BG_CARD, height=6,
            width=self.OVERLAY_WIDTH - 24,
            highlightthickness=0,
        )
        self._progress_canvas.pack(padx=12, pady=(0, 8))
        self._progress_bar = self._progress_canvas.create_rectangle(
            0, 0, 0, 6, fill=ACCENT, outline=""
        )

        tk.Frame(root, bg=BORDER, height=1).pack(fill="x", padx=12, pady=2)

        # ── Step log ───────────────────────────────────────────────
        tk.Label(
            root, text="STEPS", fg=TEXT_DIM, bg=BG,
            font=("SF Pro Mono", 9),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(6, 2))

        self._log_frame = tk.Frame(root, bg=BG)
        self._log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 6))

        # Pre-create label slots (reuse to avoid flicker)
        for _ in range(self.MAX_LOG_LINES):
            lbl = tk.Label(
                self._log_frame, text="", fg=TEXT_DIM, bg=BG,
                font=("SF Pro Mono", 9),
                anchor="w", justify="left",
            )
            lbl.pack(fill="x")
            self._log_labels.append(lbl)

        tk.Frame(root, bg=BORDER, height=1).pack(fill="x", padx=12, pady=2)

        # ── Status bar ─────────────────────────────────────────────
        self._lbl_status = tk.Label(
            root, text="● Running",
            fg=ORANGE, bg=BG_CARD,
            font=("SF Pro Display", 10, "bold"),
            anchor="w",
        )
        self._lbl_status.pack(fill="x", padx=12, pady=6)

    # ── Queue polling ──────────────────────────────────────────────

    def _poll(self):
        """Called every 80 ms on the main thread to drain the queue."""
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "step":
                    self._handle_step(payload)
                elif kind == "done":
                    self._handle_done(payload)
                    return   # stop polling
        except queue.Empty:
            pass
        if self._root:
            self._root.after(80, self._poll)

    # ── Event handlers ─────────────────────────────────────────────

    def _handle_step(self, step: dict):
        self._step_count += 1
        tool  = step.get("tool", "unknown")
        inp   = step.get("input", {})
        error = step.get("error")

        # ── Current action label ───────────────────────────────────
        label = _TOOL_LABELS.get(tool, f"🔧 {tool}")
        color = RED if error else _TOOL_COLORS.get(tool, ACCENT)
        self._lbl_current.config(text=label, fg=color)

        # ── Counter ────────────────────────────────────────────────
        self._lbl_counter.config(
            text=f"Step {self._step_count} / {self._max_steps}"
        )

        # ── Progress bar ───────────────────────────────────────────
        ratio = min(self._step_count / self._max_steps, 1.0)
        bar_w = int((self.OVERLAY_WIDTH - 24) * ratio)
        bar_color = RED if error else ACCENT
        self._progress_canvas.coords(self._progress_bar, 0, 0, bar_w, 6)
        self._progress_canvas.itemconfig(self._progress_bar, fill=bar_color)

        # ── Log entry ──────────────────────────────────────────────
        detail = self._format_step_detail(tool, inp, error)
        entry  = f"[{self._step_count:>2}] {detail}"
        self._push_log_line(entry, RED if error else _TOOL_COLORS.get(tool, TEXT))

    def _handle_done(self, payload: dict):
        success = payload.get("success", False)
        summary = payload.get("summary", "")
        short   = summary if len(summary) <= 55 else summary[:52] + "…"

        if success:
            self._lbl_current.config(text="✅ All done!", fg=GREEN)
            self._lbl_status.config(text=f"● Done  {short}", fg=GREEN)
            self._push_log_line("─── Completed ───", GREEN)
        else:
            self._lbl_current.config(text="❌ Stopped", fg=RED)
            self._lbl_status.config(text=f"● Failed  {short}", fg=RED)
            self._push_log_line(f"─── Failed: {short} ───", RED)

        # Full bar on completion
        bar_color = GREEN if success else RED
        self._progress_canvas.coords(
            self._progress_bar, 0, 0, self.OVERLAY_WIDTH - 24, 6
        )
        self._progress_canvas.itemconfig(self._progress_bar, fill=bar_color)

        # Auto-close after 3 s
        if self._root:
            self._root.after(3000, self._root.destroy)

    # ── Log helpers ────────────────────────────────────────────────

    def _push_log_line(self, text: str, color: str = TEXT):
        """Scroll the log: drop the oldest line, append new one at bottom."""
        # Shift labels up
        for i in range(len(self._log_labels) - 1):
            nxt = self._log_labels[i + 1]
            self._log_labels[i].config(text=nxt.cget("text"), fg=nxt.cget("fg"))
        # Set newest at bottom
        self._log_labels[-1].config(text=text, fg=color)

    @staticmethod
    def _format_step_detail(tool: str, inp: dict, error: str | None) -> str:
        if error:
            return f"{tool} ✗ {str(error)[:40]}"
        if tool == "screenshot":
            return "screenshot"
        if tool in ("mouse_click", "mouse_move", "mouse_double_click"):
            return f"{tool}({inp.get('x')}, {inp.get('y')})"
        if tool == "keyboard_type":
            t = str(inp.get("text", ""))
            return f'type "{t[:28]}{"…" if len(t) > 28 else ""}"'
        if tool == "keyboard_hotkey":
            keys = inp.get("keys", [])
            return f"hotkey({'+'.join(keys)})"
        if tool == "keyboard_press":
            return f"press({inp.get('key')})"
        if tool == "wait":
            return f"wait {inp.get('seconds')}s"
        if tool == "rag_query":
            q = str(inp.get("question", ""))
            return f'query "{q[:30]}{"…" if len(q) > 30 else ""}"'
        if tool in ("read_file", "write_file", "ingest_source"):
            src = inp.get("path") or inp.get("source") or ""
            return f"{tool}({str(src)[-30:]})"
        if tool == "task_complete":
            return "task_complete"
        return f"{tool}({str(inp)[:40]})"

    # ── Drag support ───────────────────────────────────────────────

    def _on_drag_start(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag_move(self, event):
        if self._root:
            dx = event.x - self._drag_x
            dy = event.y - self._drag_y
            x  = self._root.winfo_x() + dx
            y  = self._root.winfo_y() + dy
            self._root.geometry(f"+{x}+{y}")
