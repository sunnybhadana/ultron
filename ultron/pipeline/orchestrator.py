"""Orchestrator — master agent that routes natural language goals to tools.

Uses Claude's native tool_use API in a ReAct loop:
  Reason → Act → Observe → Reason → ...

The orchestrator has no hard-coded routing logic. Claude reads the
tool descriptions and decides which tool(s) to call for any goal.

Available tool categories:
  Desktop  : screenshot, zoom_region, mouse_move, mouse_click,
             mouse_double_click, keyboard_type, keyboard_hotkey,
             keyboard_press, wait
  Browser  : browser_navigate, browser_fetch_links, browser_js, browser_get_elements
  Knowledge: rag_query, ingest_source
  File     : read_file, write_file
  Control  : task_complete
"""

import base64
import logging
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ultron.config import UltronConfig
from ultron.llm.claude_llm import ClaudeLLM

logger = logging.getLogger(__name__)

# ── Safety limits ──────────────────────────────────────────────────
MAX_ITERATIONS = int(__import__("os").getenv("ORCHESTRATOR_MAX_STEPS", "30"))

# ── Tool definitions (Anthropic tool_use schema) ───────────────────
TOOLS = [
    {
        "name": "screenshot",
        "description": (
            "Capture the current screen and see what is displayed. "
            "ALWAYS call this before any mouse or keyboard action so you know "
            "exact coordinates. The image is returned so you can analyze it."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "zoom_region",
        "description": (
            "Capture and magnify a specific region of the screen for precise coordinate inspection. "
            "Use this BEFORE clicking on small or hard-to-see UI elements (URL bars, small buttons, "
            "checkboxes, menu items). The zoomed image shows the region at 3× magnification. "
            "The caption tells you the exact coordinate translation formula so coordinates you "
            "read from the zoomed image map back to real screen coordinates. "
            "Workflow: screenshot → identify approximate area → zoom_region → read exact coords → click."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "x":      {"type": "integer", "description": "Left edge of region (logical px)"},
                "y":      {"type": "integer", "description": "Top edge of region (logical px)"},
                "width":  {"type": "integer", "description": "Width of region in logical px (min 50, max 600)"},
                "height": {"type": "integer", "description": "Height of region in logical px (min 50, max 400)"},
            },
            "required": ["x", "y", "width", "height"],
        },
    },
    {
        "name": "browser_navigate",
        "description": (
            "Navigate the frontmost browser window directly to a URL or perform a search — "
            "NO mouse clicks or address bar interaction needed. "
            "This is the FASTEST and most reliable way to open URLs or search the web. "
            "Supports: full URLs ('https://example.com'), search queries ('python tutorials'), "
            "or special values 'back' and 'forward'. "
            "Use this INSTEAD of clicking the address bar whenever you need to navigate."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url_or_query": {
                    "type": "string",
                    "description": (
                        "Full URL (https://...), a search query (opens in Google), "
                        "or 'back' / 'forward' for history navigation."
                    ),
                },
                "browser": {
                    "type": "string",
                    "enum": ["Google Chrome", "Safari", "Firefox"],
                    "description": "Browser app name (default: Google Chrome)",
                },
            },
            "required": ["url_or_query"],
        },
    },
    {
        "name": "browser_js",
        "description": (
            "Execute JavaScript in the active Chrome tab and return the result. "
            "THIS IS THE MOST RELIABLE WAY TO INTERACT WITH WEB PAGE ELEMENTS — "
            "use it instead of mouse clicks for any in-page interaction. "
            "Examples:\n"
            "  Click a link by text: document.querySelector('a[href*=\"php_intro\"]').click()\n"
            "  Click by visible text: [...document.querySelectorAll('a')].find(a=>a.textContent.trim()==='PHP Introduction').click()\n"
            "  Type into a field: document.querySelector('input#search').value='hello'\n"
            "  Get page title: document.title\n"
            "  Scroll down: window.scrollBy(0, 500)\n"
            "  Get element position: JSON.stringify(document.querySelector('nav').getBoundingClientRect())\n"
            "Return value is the JavaScript expression result as a string. "
            "Use this for EVERY in-page click, form fill, or scroll — NOT mouse_click."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "JavaScript expression or statement to execute in the page context",
                },
                "browser": {
                    "type": "string",
                    "enum": ["Google Chrome", "Safari", "Firefox"],
                    "description": "Browser app name (default: Google Chrome)",
                },
            },
            "required": ["code"],
        },
    },
    {
        "name": "browser_get_elements",
        "description": (
            "Get a list of all interactive elements on the current web page "
            "(links, buttons, inputs, selects) with their text labels and hrefs. "
            "Call this BEFORE browser_js to discover what elements exist and how to target them. "
            "Returns a JSON list: [{tag, text, href, id, className}, ...]"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "browser": {
                    "type": "string",
                    "enum": ["Google Chrome", "Safari", "Firefox"],
                    "description": "Browser app name (default: Google Chrome)",
                },
                "filter": {
                    "type": "string",
                    "description": "Optional text to filter results (case-insensitive substring match on text/href)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "browser_fetch_links",
        "description": (
            "Fetch a URL via HTTP and return all links found on that page — "
            "NO Chrome permissions needed, works even without Apple Events JS. "
            "Use this when browser_js is unavailable or returns BROWSER_JS_PERMISSION_DENIED. "
            "Returns a list of (link_text, full_url) pairs. "
            "Workflow: browser_fetch_links(url) → find target URL → browser_navigate(target_url). "
            "Also useful for discovering page structure before navigating."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full URL to fetch (https://...)",
                },
                "filter": {
                    "type": "string",
                    "description": "Optional text to filter links (case-insensitive substring match on text or URL)",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "mouse_move",
        "description": "Move the mouse cursor to a screen coordinate without clicking.",
        "input_schema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Pixels from the left edge"},
                "y": {"type": "integer", "description": "Pixels from the top edge"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "mouse_click",
        "description": (
            "Move the cursor to a coordinate and click. "
            "The cursor is automatically moved to (x, y) BEFORE clicking, so you can "
            "call screenshot immediately after to verify the cursor landed on the right element. "
            "If the cursor lands on the wrong element in the screenshot, call mouse_click again "
            "with corrected coordinates. button can be 'left' (default) or 'right'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {
                    "type": "string",
                    "enum": ["left", "right", "middle"],
                    "description": "Mouse button to press (default: left)",
                },
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "mouse_double_click",
        "description": "Double-click at a coordinate. Use to open files, apps, or select words.",
        "input_schema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "keyboard_type",
        "description": (
            "Type text using the keyboard. Click the target field first, "
            "then call this to type into it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to type"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "keyboard_hotkey",
        "description": (
            "Press a keyboard shortcut. Examples: "
            "['command', 'space'] = Spotlight on Mac, "
            "['command', 'l'] = focus address bar in browser, "
            "['command', 'tab'] = switch app, "
            "['ctrl', 'c'] = copy on Windows/Linux."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Keys to hold simultaneously. Use 'command' for Mac Cmd key. "
                        "Examples: ['command','space'], ['command','l'], ['enter']"
                    ),
                },
            },
            "required": ["keys"],
        },
    },
    {
        "name": "keyboard_press",
        "description": "Press a single key: enter, escape, tab, backspace, up, down, left, right, space, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Key name to press"},
            },
            "required": ["key"],
        },
    },
    {
        "name": "wait",
        "description": (
            "Pause for a number of seconds. Use after opening apps, clicking buttons, "
            "or any action that needs time to take effect before the next screenshot."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "number",
                    "description": "How many seconds to wait (max 5)",
                },
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "rag_query",
        "description": (
            "Search Ultron's knowledge base (ingested documents) and return an answer. "
            "Use this when the goal involves information from documents, PDFs, or URLs "
            "that were previously ingested."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question to answer from the knowledge base",
                },
                "collection": {
                    "type": "string",
                    "description": "Collection name (default: 'default')",
                },
            },
            "required": ["question"],
        },
    },
    {
        "name": "ingest_source",
        "description": (
            "Ingest a file path or URL into Ultron's knowledge base so it can be "
            "queried with rag_query. Use when the goal requires learning from a "
            "new document or web page."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Absolute file path or full URL to ingest",
                },
                "collection": {
                    "type": "string",
                    "description": "Collection name (default: 'default')",
                },
            },
            "required": ["source"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the text contents of a file from disk.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative file path to read",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": (
            "Write or append content to a file on disk. "
            "Creates the file if it doesn't exist."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write"},
                "content": {"type": "string", "description": "Content to write"},
                "mode": {
                    "type": "string",
                    "enum": ["write", "append"],
                    "description": "write = overwrite, append = add to end (default: write)",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "task_complete",
        "description": (
            "Signal that the goal has been fully achieved. "
            "Call this as the final step with a summary of what was done."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Short description of what was accomplished",
                },
            },
            "required": ["summary"],
        },
    },
]

# ── System prompt ──────────────────────────────────────────────────
_OS = platform.system()  # "Darwin" on Mac, "Windows", "Linux"
_OS_LABEL = {"Darwin": "macOS", "Windows": "Windows", "Linux": "Linux"}.get(_OS, _OS)

ORCHESTRATOR_SYSTEM = f"""You are Ultron, an autonomous AI agent running on {_OS_LABEL}.

You can control the real desktop (mouse, keyboard, screen) and also query
a knowledge base of ingested documents.

COORDINATES
- Every screenshot/zoom caption tells you the coordinate space and any
  translation formula needed.
- For full screenshots: coordinates you read from the image map 1:1 to
  mouse_click / mouse_move — use them directly.
- For zoom_region images: the caption gives you the translation formula,
  e.g. "real_x = 320 + img_x / 3.0". Always apply this before clicking.
- Click the CENTRE of the target element, not its edge.

PRECISE CLICKING WORKFLOW
For any small or precise UI element (URL bar, button, checkbox, menu item):
  1. screenshot()          — get the full view
  2. zoom_region(x, y, w, h)  — crop and magnify the area around the target
  3. Read exact coordinates from the zoomed image using the caption formula
  4. mouse_click(real_x, real_y)

BROWSER INTERACTION STRATEGY (in order of preference)
------------------------------------------------------
1. NAVIGATION / SEARCH  →  browser_navigate(url_or_query)
   Never click the address bar. browser_navigate is instant and exact.

2. IN-PAGE LINKS (go to a page)  →  browser_fetch_links(url) + browser_navigate
   Fetch the current page's links, find the exact URL for the target link,
   then navigate to it directly. No Chrome permissions needed. Always works.
   Workflow:
     a. browser_fetch_links("https://current-page.com", filter="php tutorial")
     b. browser_navigate("https://exact-url-from-results.com/page")

3. IN-PAGE CLICKS (buttons, forms, JS-heavy sites)  →  browser_js(code)
   Try this if you need to click something that isn't a plain link.
   IF browser_js returns BROWSER_JS_PERMISSION_DENIED:
     → Fall back immediately to browser_fetch_links + browser_navigate
     → NEVER fall back to mouse_click for web page elements

4. NATIVE APP UI (non-browser)  →  keyboard shortcuts first, mouse_click last
   For clicking buttons/icons in native apps (not web pages):
   Try keyboard shortcut first, then zoom_region + mouse_click as last resort.

RULES
1. screenshot() to see the current state before acting.
2. For web page interaction: always use browser_js — NEVER mouse_click on web elements.
3. For browser navigation: always use browser_navigate — NEVER click address bar.
4. After a page load or major action: screenshot() once to confirm, then continue.
5. On {_OS_LABEL}: Cmd+Space=Spotlight, Cmd+Tab=switch app, Cmd+A=select all.
6. Call task_complete only when the goal is fully done.
7. For knowledge goals (questions about documents), use rag_query directly.

EFFICIENCY: Screenshots cost tokens. Only take one when you need to see
the current state to plan the next action.
"""


# ── Result dataclass ───────────────────────────────────────────────
@dataclass
class OrchestratorResult:
    goal: str
    summary: str
    steps: list[dict] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    iterations: int = 0


class Orchestrator:
    """Master agent: gives Claude a goal and a toolbox, lets it decide everything.

    Implements the ReAct loop:
      1. Send goal + conversation history + tools to Claude
      2. Claude responds with tool_use blocks
      3. Execute each tool, collect results
      4. Append results to history, go to 1
      5. Stop when Claude calls task_complete or sends a plain text reply
    """

    def __init__(self, llm: Optional[ClaudeLLM] = None):
        self._llm = llm or ClaudeLLM(max_tokens=4096)
        # Lazy-init tools only when needed
        self._screen = None
        self._mouse = None
        self._keyboard = None
        # Load calibration once at startup — applied to every click/move
        self._calibration = self._load_calibration()
        if self._calibration:
            ver = self._calibration.get("version", 1)
            if ver >= 2:
                nodes = len(self._calibration.get("grid", []))
                logger.info(
                    f"Screen calibration v2 loaded: "
                    f"{self._calibration.get('grid_cols',3)}×{self._calibration.get('grid_rows',3)} grid "
                    f"({nodes} nodes, bilinear interpolation)"
                )
            else:
                logger.info(
                    f"Screen calibration v1 loaded: "
                    f"scale=({self._calibration['scale_x']:.4f},{self._calibration['scale_y']:.4f}) "
                    f"offset=({self._calibration['offset_x']:.1f},{self._calibration['offset_y']:.1f})"
                )
        else:
            logger.info("No screen calibration found — using raw coordinates. Run 'ultron calibrate' for accuracy.")

    @staticmethod
    def _load_calibration() -> dict | None:
        """Load screen calibration from disk, or None if not present."""
        try:
            from ultron.ui.calibration import load_calibration
            return load_calibration()
        except Exception as e:
            logger.warning(f"Could not load calibration: {e}")
            return None

    def _calibrate_xy(self, x: int, y: int) -> tuple[int, int]:
        """Apply calibration correction to a coordinate pair."""
        if self._calibration is None:
            return x, y
        from ultron.ui.calibration import apply_calibration
        cx, cy = apply_calibration(x, y, self._calibration)
        if (cx, cy) != (x, y):
            logger.debug(f"Calibrated ({x},{y}) → ({cx},{cy})")
        return cx, cy

    # ── Tool lazy-loaders ──────────────────────────────────────────

    def _get_screen(self):
        if self._screen is None:
            from ultron.tools.screen_tool import ScreenTool
            self._screen = ScreenTool()
        return self._screen

    def _get_mouse(self):
        if self._mouse is None:
            from ultron.tools.mouse_tool import MouseTool
            self._mouse = MouseTool()
        return self._mouse

    def _get_keyboard(self):
        if self._keyboard is None:
            from ultron.tools.keyboard_tool import KeyboardTool
            self._keyboard = KeyboardTool()
        return self._keyboard

    # ── Screenshot history pruning ─────────────────────────────────

    @staticmethod
    def _prune_old_screenshots(messages: list[dict]) -> list[dict]:
        """Return a copy of messages with old screenshot images stripped out.

        Only the MOST RECENT screenshot tool_result keeps its image block.
        All earlier screenshot results are replaced with a short text note.
        This prevents conversation history from growing to megabytes of
        base64 data, which causes 429 rate-limit errors.
        """
        # Identify indices of user messages that contain screenshot images
        screenshot_msg_indices = []
        for i, msg in enumerate(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                    continue
                result_content = block.get("content")
                if isinstance(result_content, list) and any(
                    isinstance(c, dict) and c.get("type") == "image"
                    for c in result_content
                ):
                    screenshot_msg_indices.append(i)
                    break  # one per message is enough

        # Nothing to prune if there's only 0 or 1 screenshot
        if len(screenshot_msg_indices) <= 1:
            return messages

        # Keep the last one; strip images from all earlier ones
        to_strip = set(screenshot_msg_indices[:-1])
        pruned = []
        for i, msg in enumerate(messages):
            if i not in to_strip:
                pruned.append(msg)
                continue

            # Deep-copy the message, removing image blocks from tool_results
            new_content = []
            for block in msg.get("content", []):
                if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                    new_content.append(block)
                    continue
                result_content = block.get("content")
                if not isinstance(result_content, list):
                    new_content.append(block)
                    continue
                # Strip image blocks, keep text blocks
                text_blocks = [
                    c for c in result_content
                    if not (isinstance(c, dict) and c.get("type") == "image")
                ]
                if not text_blocks:
                    text_blocks = [{"type": "text", "text": "[screenshot — replaced to save tokens]"}]
                new_content.append({**block, "content": text_blocks})
            pruned.append({**msg, "content": new_content})

        logger.debug(f"Pruned {len(to_strip)} old screenshot image(s) from history")
        return pruned

    # ── Main entry point ───────────────────────────────────────────

    def run(self, goal: str, on_step=None) -> OrchestratorResult:
        """Run the ReAct loop until the goal is complete or max iterations hit.

        Args:
            goal: Natural language description of what to accomplish.
            on_step: Optional callback(step_dict) called after each tool execution.
                     Useful for live CLI progress display.

        Returns:
            OrchestratorResult with summary, steps, and success flag.
        """
        logger.info(f"Orchestrator starting: {goal}")
        messages = [{"role": "user", "content": goal}]
        steps = []
        iterations = 0

        while iterations < MAX_ITERATIONS:
            iterations += 1
            logger.debug(f"Iteration {iterations}")

            # ── Prune old screenshots before sending ───────────────
            # Only keep the MOST RECENT screenshot image in history.
            # Previous screenshots are worthless for deciding the next
            # action and add megabytes of tokens to every API call.
            pruned = self._prune_old_screenshots(messages)
            logger.debug(
                f"History: {len(messages)} msgs → {len(pruned)} after prune"
            )

            # ── Ask Claude what to do next ─────────────────────────
            response = self._llm.call_with_tools(
                messages=pruned,
                tools=TOOLS,
                system=ORCHESTRATOR_SYSTEM,
            )

            # Append assistant turn to history
            messages.append({"role": "assistant", "content": response.content})

            # ── Check stop conditions ──────────────────────────────
            if response.stop_reason == "end_turn":
                # Claude gave a plain text answer — goal complete
                text = next(
                    (b.text for b in response.content if hasattr(b, "text")), ""
                )
                logger.info("Orchestrator finished (end_turn)")
                return OrchestratorResult(
                    goal=goal,
                    summary=text or "Done.",
                    steps=steps,
                    success=True,
                    iterations=iterations,
                )

            if response.stop_reason != "tool_use":
                # Unexpected stop reason
                return OrchestratorResult(
                    goal=goal,
                    summary="Stopped unexpectedly.",
                    steps=steps,
                    success=False,
                    error=f"stop_reason={response.stop_reason}",
                    iterations=iterations,
                )

            # ── Execute all tool_use blocks in this turn ───────────
            tool_results = []
            done = False

            for block in response.content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input
                tool_use_id = block.id

                logger.info(f"Tool call: {tool_name}({tool_input})")
                step = {
                    "iteration": iterations,
                    "tool": tool_name,
                    "input": tool_input,
                    "output": None,
                    "error": None,
                }

                # ── Dispatch ───────────────────────────────────────
                try:
                    result_content = self._execute_tool(tool_name, tool_input)
                    step["output"] = (
                        result_content
                        if isinstance(result_content, str)
                        else "[image]"
                    )
                except Exception as exc:
                    result_content = f"Error: {exc}"
                    step["error"] = str(exc)
                    logger.error(f"Tool {tool_name} failed: {exc}")

                steps.append(step)
                if on_step:
                    on_step(step)

                # task_complete → signal loop exit
                if tool_name == "task_complete":
                    done = True
                    summary = tool_input.get("summary", "Task complete.")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": summary,
                    })
                    break

                # Build tool_result content (may include image)
                if isinstance(result_content, list):
                    # Already a rich content list (screenshot with image block)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result_content,
                    })
                else:
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": str(result_content),
                    })

            # Append tool results to conversation
            messages.append({"role": "user", "content": tool_results})

            if done:
                logger.info("Orchestrator: task_complete received")
                return OrchestratorResult(
                    goal=goal,
                    summary=summary,
                    steps=steps,
                    success=True,
                    iterations=iterations,
                )

        # Hit iteration limit
        logger.warning(f"Orchestrator hit max iterations ({MAX_ITERATIONS})")
        return OrchestratorResult(
            goal=goal,
            summary=f"Reached maximum steps ({MAX_ITERATIONS}) without completing.",
            steps=steps,
            success=False,
            error="max_iterations_exceeded",
            iterations=iterations,
        )

    # ── Tool execution dispatch ────────────────────────────────────

    def _execute_tool(self, name: str, inputs: dict):
        """Dispatch a tool call and return the result content.

        Returns either:
          - str  → plain text result
          - list → rich content blocks (used for screenshot images)
        """
        # ── Screenshot — returns image content block ───────────────
        if name == "screenshot":
            return self._tool_screenshot()

        if name == "zoom_region":
            return self._tool_zoom_region(
                inputs["x"], inputs["y"],
                inputs["width"], inputs["height"],
            )

        if name == "browser_navigate":
            return self._tool_browser_navigate(
                inputs["url_or_query"],
                inputs.get("browser", "Google Chrome"),
            )

        if name == "browser_js":
            return self._tool_browser_js(
                inputs["code"],
                inputs.get("browser", "Google Chrome"),
            )

        if name == "browser_get_elements":
            return self._tool_browser_get_elements(
                inputs.get("browser", "Google Chrome"),
                inputs.get("filter", ""),
            )

        if name == "browser_fetch_links":
            return self._tool_browser_fetch_links(
                inputs["url"],
                inputs.get("filter", ""),
            )

        # ── Mouse tools (calibration applied to all coordinates) ──────
        if name == "mouse_move":
            x, y = self._calibrate_xy(inputs["x"], inputs["y"])
            r = self._get_mouse().move(x, y)
            return r.output if r.success else f"Error: {r.error}"

        if name == "mouse_click":
            x, y = self._calibrate_xy(inputs["x"], inputs["y"])
            mouse = self._get_mouse()
            # Move first so the cursor is visible in any subsequent screenshot
            mv = mouse.move(x, y)
            if not mv.success:
                return f"Error moving to position: {mv.error}"
            import time as _time; _time.sleep(0.12)   # let cursor settle
            r = mouse.click(x, y, button=inputs.get("button", "left"))
            return r.output if r.success else f"Error: {r.error}"

        if name == "mouse_double_click":
            x, y = self._calibrate_xy(inputs["x"], inputs["y"])
            r = self._get_mouse().double_click(x, y)
            return r.output if r.success else f"Error: {r.error}"

        # ── Keyboard tools ─────────────────────────────────────────
        if name == "keyboard_type":
            r = self._get_keyboard().type_text(inputs["text"])
            return r.output if r.success else f"Error: {r.error}"

        if name == "keyboard_hotkey":
            keys = inputs.get("keys", [])
            r = self._get_keyboard().hotkey(*keys)
            return r.output if r.success else f"Error: {r.error}"

        if name == "keyboard_press":
            r = self._get_keyboard().press_key(inputs["key"])
            return r.output if r.success else f"Error: {r.error}"

        # ── Wait ───────────────────────────────────────────────────
        if name == "wait":
            secs = min(float(inputs.get("seconds", 1)), 5.0)
            time.sleep(secs)
            return f"Waited {secs}s"

        # ── Knowledge tools ────────────────────────────────────────
        if name == "rag_query":
            return self._tool_rag_query(
                inputs["question"],
                inputs.get("collection", "default"),
            )

        if name == "ingest_source":
            return self._tool_ingest(
                inputs["source"],
                inputs.get("collection", "default"),
            )

        # ── File tools ─────────────────────────────────────────────
        if name == "read_file":
            return self._tool_read_file(inputs["path"])

        if name == "write_file":
            return self._tool_write_file(
                inputs["path"],
                inputs["content"],
                inputs.get("mode", "write"),
            )

        # ── task_complete is handled in the loop, shouldn't reach here ─
        if name == "task_complete":
            return inputs.get("summary", "Done.")

        raise ValueError(f"Unknown tool: {name}")

    # ── Individual tool implementations ───────────────────────────

    def _tool_screenshot(self) -> list:
        """Take screenshot and return it resized to LOGICAL resolution.

        Coordinate accuracy fix
        -----------------------
        On Retina / HiDPI displays pyautogui.screenshot() captures at the
        physical pixel resolution (e.g. 2880×1800 on a 14" MacBook Pro),
        but pyautogui.click() / moveTo() use *logical* coordinates
        (e.g. 1440×900).  If we sent the raw Retina image to Claude and
        Claude said "click x=720", pyautogui would click at logical
        position 720 — which maps to the centre of a 1440-wide screen.
        But Claude was looking at a 2880-wide image so it thought x=720
        was a quarter of the way across.  The click lands in the wrong
        place.

        Fix: always resize the screenshot to the logical resolution before
        sending.  Claude's coordinates then correspond 1-to-1 with what
        pyautogui expects.  We cap at 1440px wide for very large monitors
        and scale proportionally if the logical width exceeds that cap,
        adding an explicit note so Claude knows the scale factor.
        """
        import io
        import pyautogui
        from PIL import Image as PILImage

        # Logical resolution = coordinate space pyautogui uses for clicks
        logical_w, logical_h = pyautogui.size()

        screen = self._get_screen()
        result = screen.screenshot()
        if not result.success:
            return [{"type": "text", "text": f"Screenshot failed: {result.error}"}]

        img = PILImage.open(result.output)

        # Step 1 — map physical pixels → logical pixels
        # (on non-Retina screens this is a no-op)
        if img.width != logical_w or img.height != logical_h:
            img = img.resize((logical_w, logical_h), PILImage.LANCZOS)

        # Step 2 — only downscale for very large monitors (>2048px logical).
        # Keeping the image at logical resolution means coordinates Claude reads
        # map 1:1 to pyautogui — NO multiplier math needed.
        # 2048 covers all common laptops (1792, 1920) without an extra scale step.
        MAX_SEND_WIDTH = 2048
        coord_note = ""
        if logical_w > MAX_SEND_WIDTH:
            scale = MAX_SEND_WIDTH / logical_w
            send_w = MAX_SEND_WIDTH
            send_h = int(logical_h * scale)
            img = img.resize((send_w, send_h), PILImage.LANCZOS)
            coord_note = (
                f" NOTE: image downscaled from {logical_w}×{logical_h} to "
                f"{send_w}×{send_h}. Scale factor={1/scale:.4f}. "
                f"Multiply image coordinates by {1/scale:.4f} before clicking."
            )

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        b64 = base64.standard_b64encode(buf.getvalue()).decode()

        return [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                },
            },
            {
                "type": "text",
                "text": (
                    f"Screenshot taken. "
                    f"Coordinate space: {logical_w}×{logical_h}px logical "
                    f"(use these values directly for mouse_click / mouse_move)."
                    f"{coord_note}"
                ),
            },
        ]

    def _tool_zoom_region(self, x: int, y: int, width: int, height: int) -> list:
        """Crop a region of the screen and return it magnified 3× for precise inspection.

        The returned caption includes an exact coordinate translation formula so
        Claude can convert from zoomed-image pixels back to real screen coordinates.
        """
        import io
        import pyautogui
        from PIL import Image as PILImage

        logical_w, logical_h = pyautogui.size()

        # Clamp region to screen bounds
        x      = max(0, min(x, logical_w - 1))
        y      = max(0, min(y, logical_h - 1))
        width  = max(50, min(width,  logical_w - x, 600))
        height = max(50, min(height, logical_h - y, 400))

        # Take full screenshot resized to logical resolution
        screen = self._get_screen()
        result = screen.screenshot()
        if not result.success:
            return [{"type": "text", "text": f"Screenshot failed: {result.error}"}]

        img = PILImage.open(result.output)
        if img.width != logical_w or img.height != logical_h:
            img = img.resize((logical_w, logical_h), PILImage.LANCZOS)

        # Crop to the requested region
        crop = img.crop((x, y, x + width, y + height))

        # Upscale 3× for fine detail
        zoom = 3.0
        zoomed = crop.resize(
            (int(width * zoom), int(height * zoom)),
            PILImage.LANCZOS,   # LANCZOS keeps text readable when upscaling
        )

        buf = io.BytesIO()
        zoomed.save(buf, format="PNG", optimize=True)
        b64 = base64.standard_b64encode(buf.getvalue()).decode()

        caption = (
            f"Zoomed region: origin=({x},{y}) size={width}×{height}px "
            f"displayed at {zoom}× magnification ({zoomed.width}×{zoomed.height}px image). "
            f"COORDINATE TRANSLATION: real_x = {x} + img_x / {zoom:.1f},  "
            f"real_y = {y} + img_y / {zoom:.1f}. "
            f"Example: if you see the target at img_x=150, img_y=60 in this image, "
            f"click at real_x={x}+150/{zoom:.1f}={round(x+150/zoom)}, "
            f"real_y={y}+60/{zoom:.1f}={round(y+60/zoom)}."
        )

        return [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                },
            },
            {"type": "text", "text": caption},
        ]

    def _tool_browser_navigate(self, url_or_query: str, browser: str = "Google Chrome") -> str:
        """Navigate the frontmost browser to a URL or search query via AppleScript/shell.

        On macOS: uses AppleScript to set the active tab URL directly — no mouse needed.
        On Linux/Windows: falls back to keyboard_hotkey Cmd/Ctrl+L + type + Enter.
        """
        import subprocess, platform, urllib.parse

        # Resolve search queries → Google URL
        raw = url_or_query.strip()
        if raw == "back":
            nav_url = None
            action = "back"
        elif raw == "forward":
            nav_url = None
            action = "forward"
        elif raw.startswith("http://") or raw.startswith("https://"):
            nav_url = raw
            action = "navigate"
        else:
            # Treat as a search query
            nav_url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(raw)
            action = "navigate"

        os_name = platform.system()

        if os_name == "Darwin":
            # macOS — use AppleScript
            if action == "navigate":
                # Escape double-quotes in URL
                safe_url = nav_url.replace('"', '%22')
                script = f'''
tell application "{browser}"
    activate
    if (count of windows) = 0 then
        make new window
    end if
    set URL of active tab of front window to "{safe_url}"
end tell
'''
            elif action == "back":
                script = f'''
tell application "{browser}" to activate
tell application "System Events"
    keystroke "[" using command down
end tell
'''
            else:  # forward
                script = f'''
tell application "{browser}" to activate
tell application "System Events"
    keystroke "]" using command down
end tell
'''
            try:
                subprocess.run(
                    ["osascript", "-e", script],
                    capture_output=True, text=True, timeout=8,
                )
                if action == "navigate":
                    return f"Navigated {browser} to: {nav_url}"
                return f"Browser went {action}"
            except subprocess.TimeoutExpired:
                return f"AppleScript timed out — browser may be slow to respond"
            except Exception as e:
                # Fall through to keyboard fallback
                logger.warning(f"AppleScript navigation failed: {e} — falling back to keyboard")

        # Fallback: keyboard-based navigation (also used on Linux/Windows)
        mod = "command" if os_name == "Darwin" else "ctrl"
        kb = self._get_keyboard()
        kb.hotkey(mod, "l")          # focus address bar
        time.sleep(0.3)
        kb.hotkey(mod, "a")          # select all existing text
        time.sleep(0.1)
        target = nav_url if action == "navigate" else ("back" if action == "back" else "forward")
        kb.type_text(target)
        time.sleep(0.1)
        kb.press_key("enter")
        return f"Typed '{target}' into address bar (keyboard fallback)"

    def _tool_browser_js(self, code: str, browser: str = "Google Chrome") -> str:
        """Execute JavaScript in the active browser tab and return the result.

        Uses AppleScript to call Chrome's execute javascript command.
        This is the most reliable way to interact with web page elements —
        it bypasses screenshot coordinate estimation entirely.
        """
        import subprocess, json, platform

        if platform.system() != "Darwin":
            return "browser_js is only supported on macOS. Use mouse_click for element interaction on other platforms."

        # Escape backslashes and double-quotes for embedding in AppleScript string
        safe_code = code.replace("\\", "\\\\").replace('"', '\\"')

        script = f'''
tell application "{browser}"
    if (count of windows) = 0 then return "error: no browser window open"
    set jsResult to execute active tab of front window javascript "{safe_code}"
    if jsResult is missing value then
        return "done"
    else
        return jsResult as string
    end if
end tell
'''
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=15,
            )
            stderr = proc.stderr.strip()
            stdout = proc.stdout.strip()
            if proc.returncode != 0 and stderr:
                # Detect the "Allow JavaScript from Apple Events" Chrome security block
                if "Executing JavaScript" in stderr or "not allowed" in stderr or "execution error" in stderr:
                    return (
                        "BROWSER_JS_PERMISSION_DENIED: Chrome requires 'Allow JavaScript from Apple Events' "
                        "to be enabled. To enable: open Chrome → View menu → Developer → "
                        "Allow JavaScript from Apple Events. "
                        "ALTERNATIVE: Use browser_fetch_links(url) to discover page links, "
                        "then browser_navigate(url) to go directly to the correct page — "
                        "no Chrome permission needed."
                    )
                return f"JS error: {stderr}"
            return stdout if stdout else "done (no return value)"
        except subprocess.TimeoutExpired:
            return "JS execution timed out (>15s)"
        except Exception as e:
            return f"browser_js failed: {e}"

    def _tool_browser_get_elements(self, browser: str = "Google Chrome", filter_text: str = "") -> str:
        """Return a list of interactive elements on the current page as JSON.

        Runs a JS snippet that collects all links, buttons, inputs and selects,
        then filters by text/href if requested.  Claude uses the result to
        choose the correct element selector for browser_js clicks.
        """
        js = r"""
(function() {
  var els = Array.from(document.querySelectorAll('a, button, input, select, textarea, [role="button"], [role="link"], [role="tab"]'));
  var results = els.slice(0, 200).map(function(el) {
    var text = (el.textContent || el.value || el.placeholder || el.title || el.alt || '').trim().replace(/\s+/g, ' ').slice(0, 80);
    return {
      tag:       el.tagName.toLowerCase(),
      text:      text,
      href:      el.href   || '',
      id:        el.id     || '',
      cls:       el.className ? el.className.toString().split(' ').slice(0,3).join(' ') : '',
      type:      el.type   || '',
      name:      el.name   || ''
    };
  }).filter(function(e) { return e.text || e.href || e.id; });
  return JSON.stringify(results);
})()
"""
        raw = self._tool_browser_js(js, browser)

        # Parse and optionally filter
        try:
            import json
            items = json.loads(raw)
            if filter_text:
                fl = filter_text.lower()
                items = [i for i in items if
                         fl in i.get("text", "").lower() or
                         fl in i.get("href", "").lower() or
                         fl in i.get("id",   "").lower()]
            # Format as readable table for Claude
            lines = ["tag  | text (truncated)                          | href / id"]
            lines.append("-" * 80)
            for i in items[:60]:
                href_or_id = i.get("href") or ("#" + i["id"] if i.get("id") else i.get("cls", ""))
                lines.append(f"{i['tag']:<5}| {i['text']:<42}| {href_or_id[:30]}")
            if len(items) > 60:
                lines.append(f"... ({len(items) - 60} more elements, use filter= to narrow down)")
            return "\n".join(lines)
        except Exception:
            # Return raw if JSON parse fails
            return raw[:3000]

    def _tool_browser_fetch_links(self, url: str, filter_text: str = "") -> str:
        """Fetch a URL over HTTP and extract all links — no Chrome JS permission needed.

        Uses httpx + BeautifulSoup.  Returns a table of (text, full_url) pairs.
        Claude uses this to discover exact URLs, then calls browser_navigate(url).
        """
        try:
            import httpx
            from urllib.parse import urljoin, urlparse
        except ImportError:
            return "httpx is required: pip install httpx"

        try:
            from bs4 import BeautifulSoup
        except ImportError:
            # Minimal fallback using regex if bs4 not available
            import re
            try:
                r = httpx.get(url, timeout=10, follow_redirects=True,
                              headers={"User-Agent": "Mozilla/5.0"})
                hrefs = re.findall(r'href=["\']([^"\']+)["\']', r.text)
                base = url
                links = []
                for h in hrefs:
                    full = urljoin(base, h)
                    if full.startswith("http"):
                        links.append(("(no text)", full))
                if filter_text:
                    fl = filter_text.lower()
                    links = [(t, u) for t, u in links if fl in t.lower() or fl in u.lower()]
                return "\n".join(f"{t[:40]:<42} {u}" for t, u in links[:80])
            except Exception as e:
                return f"fetch failed: {e}"

        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 Chrome/120 Safari/537.36"
                )
            }
            r = httpx.get(url, timeout=12, follow_redirects=True, headers=headers)
            soup = BeautifulSoup(r.text, "html.parser")

            base_url = url
            results = []
            seen = set()
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if not href or href.startswith("#") or href.startswith("javascript:"):
                    continue
                full_url = urljoin(base_url, href)
                if not full_url.startswith("http"):
                    continue
                text = a.get_text(strip=True).replace("\n", " ")[:60] or "(no text)"
                key = full_url
                if key in seen:
                    continue
                seen.add(key)
                results.append((text, full_url))

            # Apply filter
            if filter_text:
                fl = filter_text.lower()
                results = [(t, u) for t, u in results if fl in t.lower() or fl in u.lower()]

            if not results:
                return f"No links found on {url}" + (f" matching '{filter_text}'" if filter_text else "")

            lines = [f"Links on {url}  ({len(results)} found):"]
            lines.append(f"{'Link text':<45} URL")
            lines.append("-" * 100)
            for text, link_url in results[:80]:
                lines.append(f"{text:<45} {link_url}")
            if len(results) > 80:
                lines.append(f"... {len(results)-80} more. Use filter= to narrow down.")
            lines.append("\nTo navigate: browser_navigate(url)")
            return "\n".join(lines)

        except httpx.TimeoutException:
            return f"Timeout fetching {url}"
        except Exception as e:
            return f"browser_fetch_links failed: {e}"

    def _tool_rag_query(self, question: str, collection: str = "default") -> str:
        """Query the knowledge base and return the answer."""
        try:
            from ultron.pipeline.query_pipeline import QueryPipeline
            pipeline = QueryPipeline()
            result = pipeline.ask(question, collection=collection)
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])
            if sources:
                src_lines = "\n".join(
                    f"  - {s['source']}" + (f" (page {s['page']})" if s.get("page") else "")
                    for s in sources[:3]
                )
                return f"{answer}\n\nSources:\n{src_lines}"
            return answer
        except Exception as e:
            return f"Knowledge base query failed: {e}"

    def _tool_ingest(self, source: str, collection: str = "default") -> str:
        """Ingest a file or URL into the knowledge base."""
        try:
            from ultron.pipeline.ingest_pipeline import IngestPipeline
            pipeline = IngestPipeline()
            result = pipeline.ingest(source, collection=collection)
            chunks = result.get("num_chunks", 0)
            return f"Ingested '{source}' — {chunks} chunks stored in '{collection}'."
        except Exception as e:
            return f"Ingestion failed: {e}"

    def _tool_read_file(self, path: str) -> str:
        """Read a file from disk."""
        try:
            content = Path(path).read_text(encoding="utf-8", errors="replace")
            # Truncate very long files
            if len(content) > 8000:
                content = content[:8000] + "\n... [truncated]"
            return content
        except Exception as e:
            return f"Read failed: {e}"

    def _tool_write_file(self, path: str, content: str, mode: str = "write") -> str:
        """Write content to a file."""
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            write_mode = "a" if mode == "append" else "w"
            p.write_text(content, encoding="utf-8") if write_mode == "w" else \
                p.open("a", encoding="utf-8").write(content)
            return f"Written to '{path}' ({len(content)} chars, mode={mode})."
        except Exception as e:
            return f"Write failed: {e}"
