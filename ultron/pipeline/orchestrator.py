"""Orchestrator — master agent that routes natural language goals to tools.

Uses Claude's native tool_use API in a ReAct loop:
  Reason → Act → Observe → Reason → ...

The orchestrator has no hard-coded routing logic. Claude reads the
tool descriptions and decides which tool(s) to call for any goal.

Available tool categories:
  Desktop  : screenshot, zoom_region, mouse_move, mouse_click,
             mouse_double_click, keyboard_type, keyboard_hotkey,
             keyboard_press, wait
  Native   : ax_list_elements, ax_find, ax_click  (macOS Accessibility API — exact)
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

# Minimum seconds to wait between successive API calls in the ReAct loop.
# Prevents rapid-fire 429 rate-limit errors on busy accounts.
# Override: ULTRON_LOOP_DELAY=0 to disable (e.g. in tests).
LOOP_DELAY = float(__import__("os").getenv("ULTRON_LOOP_DELAY", "2.5"))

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
        "name": "app_control",
        "description": (
            "Open, close, focus, or check if any application is running — "
            "works on macOS, Windows, and Linux WITHOUT needing screen permissions. "
            "ALWAYS prefer this over keyboard shortcuts or mouse clicks for app lifecycle. "
            "Actions:\n"
            "  open  — launch the app if not already running\n"
            "  close — quit the app gracefully\n"
            "  focus — bring the app to the foreground\n"
            "  check — return whether the app is currently running\n"
            "Examples: app_control(app='Google Chrome', action='open')\n"
            "          app_control(app='Spotify', action='close')\n"
            "          app_control(app='VS Code', action='focus')\n"
            "If this tool fails, fall back to screenshot + keyboard/mouse approach."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "description": "Application name, e.g. 'Google Chrome', 'Spotify', 'VS Code', 'Finder', 'Slack'",
                },
                "action": {
                    "type": "string",
                    "enum": ["open", "close", "focus", "check"],
                    "description": "What to do: open, close, focus (bring to front), or check (is it running?)",
                },
            },
            "required": ["app", "action"],
        },
    },
    {
        "name": "get_current_url",
        "description": (
            "Return the URL currently loaded in the frontmost browser tab. "
            "Use this after navigating to confirm the exact page URL — "
            "especially useful after clicking a link, so you can learn the direct URL "
            "for future runs (avoids multi-step navigation next time)."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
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
        "name": "ax_list_elements",
        "description": (
            "List all interactive UI elements in the frontmost app using the macOS "
            "Accessibility API — returns exact roles, labels, and positions. "
            "Call this FIRST to discover what's on screen before ax_click. "
            "Much faster than a screenshot + visual analysis for native apps."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "description": "App name or bundle ID (e.g. 'Google Chrome', 'com.apple.finder'). Omit for frontmost app.",
                },
                "filter": {
                    "type": "string",
                    "description": "Optional text to filter results by label or role (case-insensitive)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "ax_find",
        "description": (
            "Find a specific UI element by natural language description using the macOS "
            "Accessibility API. Returns the element's EXACT screen position and bounding box "
            "— no coordinate estimation, no screenshot needed. "
            "Use this to get precise coordinates before mouse_click, or to verify an element exists. "
            "Example queries: 'PHP Introduction link', 'search box', 'submit button', 'address bar'"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the element to find",
                },
                "app": {
                    "type": "string",
                    "description": "App name or bundle ID. Omit for frontmost app.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "ax_click",
        "description": (
            "Find a UI element by natural language description and click it — "
            "using the macOS Accessibility API for EXACT positioning. "
            "This is the most accurate way to click any element in a native app. "
            "No screenshot, no coordinate guessing — the OS tells us exactly where the element is. "
            "Automatically logs training data for future model improvement. "
            "Use this for: any button, link, menu item, text field, checkbox in native apps or browser chrome. "
            "Example: ax_click('PHP Introduction link'), ax_click('address bar'), ax_click('New Tab button')"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the element to click",
                },
                "app": {
                    "type": "string",
                    "description": "App name or bundle ID. Omit for frontmost app.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "vision_find",
        "description": (
            "Use OmniParser (AI vision model) to find a UI element on screen by description "
            "and return its exact coordinates — or click it directly. "
            "Works on ANY app and ANY OS — purely screenshot-based, no Accessibility API needed. "
            "Use this when ax_click fails, when targeting web page content, or on non-macOS systems. "
            "OmniParser detects every visible button/link/input from the screenshot pixels. "
            "Examples: vision_find('PHP Introduction link'), vision_find('Next button', click=true)"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of the element to find",
                },
                "click": {
                    "type": "boolean",
                    "description": "If true, click the element after finding it. Default false.",
                },
            },
            "required": ["query"],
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

# ── Built-in recipe library ────────────────────────────────────────
# Zero-LLM recipes for the most common system tasks.
# Format: {"keywords": [...], "steps": [(tool_name, inputs_dict), ...]}
# A goal matches if ANY keyword phrase appears (case-insensitive) in it.
# Steps are executed directly — no API call, instant, 100% reliable.
# Add "verify": (tool, inputs, expected_substr) to confirm each step worked.
_BUILTIN_RECIPES: list[dict] = [
    # ── Browser ───────────────────────────────────────────────────
    {
        "keywords": ["open chrome", "launch chrome", "start chrome", "open google chrome"],
        "steps": [
            ("app_control", {"app": "Google Chrome", "action": "open"}),
        ],
        "verify": ("app_control", {"app": "Google Chrome", "action": "check"}, "running"),
    },
    {
        "keywords": ["close chrome", "quit chrome", "exit chrome", "close google chrome"],
        "steps": [("app_control", {"app": "Google Chrome", "action": "close"})],
    },
    {
        "keywords": ["open firefox", "launch firefox", "start firefox"],
        "steps": [("app_control", {"app": "Firefox", "action": "open"})],
        "verify": ("app_control", {"app": "Firefox", "action": "check"}, "running"),
    },
    {
        "keywords": ["close firefox", "quit firefox"],
        "steps": [("app_control", {"app": "Firefox", "action": "close"})],
    },
    {
        "keywords": ["open safari", "launch safari"],
        "steps": [("app_control", {"app": "Safari", "action": "open"})],
        "verify": ("app_control", {"app": "Safari", "action": "check"}, "running"),
    },
    {
        "keywords": ["close safari", "quit safari"],
        "steps": [("app_control", {"app": "Safari", "action": "close"})],
    },
    # ── Developer tools ───────────────────────────────────────────
    {
        "keywords": ["open vscode", "open vs code", "open visual studio code", "launch vscode"],
        "steps": [("app_control", {"app": "VS Code", "action": "open"})],
        "verify": ("app_control", {"app": "VS Code", "action": "check"}, "running"),
    },
    {
        "keywords": ["close vscode", "close vs code", "quit vscode"],
        "steps": [("app_control", {"app": "VS Code", "action": "close"})],
    },
    {
        "keywords": ["open terminal", "launch terminal", "open iterm", "launch iterm"],
        "steps": [("app_control", {"app": "Terminal", "action": "open"})],
    },
    # ── Media & communication ─────────────────────────────────────
    {
        "keywords": ["open spotify", "launch spotify", "start spotify"],
        "steps": [("app_control", {"app": "Spotify", "action": "open"})],
        "verify": ("app_control", {"app": "Spotify", "action": "check"}, "running"),
    },
    {
        "keywords": ["close spotify", "quit spotify"],
        "steps": [("app_control", {"app": "Spotify", "action": "close"})],
    },
    {
        "keywords": ["open slack", "launch slack"],
        "steps": [("app_control", {"app": "Slack", "action": "open"})],
    },
    {
        "keywords": ["close slack", "quit slack"],
        "steps": [("app_control", {"app": "Slack", "action": "close"})],
    },
    {
        "keywords": ["open discord", "launch discord"],
        "steps": [("app_control", {"app": "Discord", "action": "open"})],
    },
    {
        "keywords": ["open zoom", "launch zoom", "start zoom"],
        "steps": [("app_control", {"app": "Zoom", "action": "open"})],
    },
    # ── System ────────────────────────────────────────────────────
    {
        "keywords": ["open finder", "launch finder", "show finder"],
        "steps": [("app_control", {"app": "Finder", "action": "open"})],
    },
    {
        "keywords": ["open notes", "launch notes"],
        "steps": [("app_control", {"app": "Notes", "action": "open"})],
    },
    {
        "keywords": ["open calculator", "launch calculator"],
        "steps": [("app_control", {"app": "Calculator", "action": "open"})],
    },
    {
        "keywords": ["take a screenshot", "capture screen", "take screenshot"],
        "steps": [("screenshot", {})],
    },
    {
        "keywords": ["lock screen", "lock the screen", "lock my screen"],
        "steps": [("keyboard_hotkey", {"keys": ["command", "ctrl", "q"]})],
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

CLICKING STRATEGY — STRICT PRIORITY ORDER
------------------------------------------
For any element you need to click, follow this order top-to-bottom.
Only move to the next step if the current one fails or is not applicable.

STEP 1 → ax_click(description)          [best for native apps — macOS only]
   The macOS Accessibility API gives the OS-exact position of every element.
   No coordinates, no guessing.
   Examples: ax_click("PHP Introduction"), ax_click("Next button")
   Call ax_list_elements(filter="keyword") first if unsure of the exact label.

STEP 2 → vision_find(query, click=true)  [best for web content & cross-platform]
   OmniParser AI model reads the screenshot and finds ANY visible element.
   Works on every app, every OS — purely pixel-based, no OS API needed.
   Use when ax_click fails or for web page content (links, buttons inside pages).
   Examples: vision_find("PHP Introduction link", click=true)
             vision_find("Next button", click=true)

STEP 3 → browser_navigate(url_or_query)  [for navigating to a URL]
   Direct URL navigation — never clicks anything.

STEP 4 → browser_fetch_links + browser_navigate  [for clicking a known link]
   When vision_find and ax_click both fail AND you can find the URL:
     a. browser_fetch_links(current_url, filter="keyword") → find exact href
     b. browser_navigate(exact_url)                        → go there

STEP 5 → browser_js(code)               [last web resort — often fails]
   ⚠ ONLY use if all above failed.
   ⚠ Requires "Allow JavaScript from Apple Events" in Chrome — usually disabled.
   ⚠ If it returns BROWSER_JS_PERMISSION_DENIED, do NOT retry. Use step 4.

STEP 6 → mouse_click(x, y)              [absolute last resort]
   Only when everything above fails.
   Use zoom_region first to read precise coordinates.

RULES
1. screenshot() to see the current state before acting.
2. For web links and buttons: follow the 5-step priority above — do NOT jump
   straight to browser_js. ax_click works for Chrome web content.
3. For browser navigation: always use browser_navigate — NEVER click address bar.
4. After a page load or major action: screenshot() once to confirm, then continue.
5. On {_OS_LABEL}: Cmd+Space=Spotlight, Cmd+Tab=switch app, Cmd+A=select all.
6. Call task_complete only when the goal is fully done.
7. For knowledge goals (questions about documents), use rag_query directly.

EFFICIENCY: Screenshots cost tokens. Only take one when you need to see
the current state to plan the next action.

OUTPUT FORMAT — MANDATORY (saves tokens and API costs)
------------------------------------------------------
- Respond with tool calls ONLY. No explanation, no commentary, no "I will now...".
- If you must reason first, ONE sentence max — then the tool call.
- Never describe what you just did — the tool result already shows it.
- Never say "Let me", "I'll", "Now I will", "I can see", "It seems", "I notice".
- task_complete summary: 1-2 sentences only — what was done, nothing else.
- Wrong example:  "I can see the Chrome browser is visible on the screen.
                   I will now click the close button to close it."
- Right example:  [tool call: ax_click("close button")]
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
        # 1024 tokens is plenty for tool calls + short reasoning.
        # Cutting from 4096 saves ~75% of output token cost per iteration.
        self._llm = llm or ClaudeLLM(max_tokens=1024)
        # Lazy-init tools only when needed
        self._screen = None
        self._mouse = None
        self._keyboard = None
        self._ax_tool = None       # AccessibilityTool — initialised on first use
        self._vision_service = None  # VisionService — initialised on first use
        self._experience_store = None  # ExperienceStore — lazy init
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

    def _get_experience_store(self):
        """Lazy-init the ExperienceStore (ChromaDB backed)."""
        if self._experience_store is None:
            try:
                from ultron.vectorstore.chroma_store import ChromaVectorStore
                from ultron.memory.experience_store import ExperienceStore
                from ultron.config import UltronConfig
                vs = ChromaVectorStore(
                    persist_dir=UltronConfig.CHROMA_PERSIST_DIR
                )
                self._experience_store = ExperienceStore(vs)
            except Exception as e:
                logger.warning(f"ExperienceStore unavailable: {e}")
                self._experience_store = None
        return self._experience_store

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

    # How many of the most-recent tool-result turns to keep at full length.
    # Older turns beyond this window have their text truncated to 120 chars.
    _TOOL_RESULT_KEEP_FULL = 4
    # Characters to keep when truncating old tool result text
    _TOOL_RESULT_TRUNC_LEN = 120

    @staticmethod
    def _prune_old_tool_results(messages: list[dict],
                                keep_full: int = 4,
                                trunc_len: int = 120) -> list[dict]:
        """Truncate text in old tool_result turns to save input tokens.

        The most recent `keep_full` tool-result user turns are kept intact
        (Claude needs full context for recent steps).  Older ones are trimmed
        to `trunc_len` characters — enough to remind Claude what happened
        without sending kilobytes of stale text.

        Screenshots are handled separately by _prune_old_screenshots and
        are not touched here.
        """
        # Collect indices of user messages that are pure tool_result batches
        tool_result_indices = []
        for i, msg in enumerate(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            # Only consider messages whose every block is a tool_result
            if all(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in content
            ):
                tool_result_indices.append(i)

        # Keep the most recent `keep_full` intact, truncate the rest
        if len(tool_result_indices) <= keep_full:
            return messages

        to_truncate = set(tool_result_indices[:-keep_full])
        pruned = []
        for i, msg in enumerate(messages):
            if i not in to_truncate:
                pruned.append(msg)
                continue

            # Truncate text content in each tool_result block
            new_content = []
            for block in msg.get("content", []):
                if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                    new_content.append(block)
                    continue

                result_content = block.get("content")
                if isinstance(result_content, str):
                    # Plain string content
                    if len(result_content) > trunc_len:
                        result_content = result_content[:trunc_len] + "…[truncated]"
                    new_content.append({**block, "content": result_content})
                elif isinstance(result_content, list):
                    # Rich content list — truncate text blocks, skip images
                    new_blocks = []
                    for c in result_content:
                        if isinstance(c, dict) and c.get("type") == "image":
                            continue  # already handled by _prune_old_screenshots
                        if isinstance(c, dict) and c.get("type") == "text":
                            txt = c.get("text", "")
                            if len(txt) > trunc_len:
                                txt = txt[:trunc_len] + "…[truncated]"
                            new_blocks.append({**c, "text": txt})
                        else:
                            new_blocks.append(c)
                    if not new_blocks:
                        new_blocks = [{"type": "text", "text": "[result truncated]"}]
                    new_content.append({**block, "content": new_blocks})
                else:
                    new_content.append(block)

            pruned.append({**msg, "content": new_content})

        logger.debug(
            f"Truncated {len(to_truncate)} old tool-result turn(s) in history"
        )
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

        # ── Loop-breaker counters ───────────────────────────────────
        # Track how many times each "query root word" (first word of
        # a vision_find / ax_click query) has been tried consecutively.
        # After LOOP_BREAK_THRESHOLD retries we inject a live system-
        # prompt warning so Claude switches strategy automatically.
        LOOP_BREAK_THRESHOLD = 3
        query_retry_counts: dict[str, int] = {}   # {root_word → count}

        # ── Fast path 1: built-in recipe ───────────────────────────
        # Check the hard-coded recipe library first — zero LLM, instant.
        # Covers the ~20 most common system tasks (open/close apps, etc.).
        try:
            recipe_result = self._try_builtin_recipe(goal, on_step=on_step)
            if recipe_result:
                logger.info("Task completed via built-in recipe (no LLM used)")
                return recipe_result
        except Exception as e:
            logger.debug(f"Built-in recipe check failed: {e}")

        # ── Recall past experience ──────────────────────────────────
        # Look up similar tasks we've completed before.
        # If confidence is high enough → replay directly (fast path 2).
        # Otherwise → inject hints into system prompt (normal path).
        exp_store = self._get_experience_store()
        experience_hints = ""
        if exp_store:
            try:
                similar = exp_store.find_similar(goal, top_k=1)
                if similar:
                    best = similar[0]
                    if (
                        best.score >= self.REPLAY_CONFIDENCE_THRESHOLD
                        and best.success
                        and best.key_steps
                    ):
                        # ── Fast path 2: experience replay ──────────
                        # High-confidence match — try executing the
                        # recorded steps directly without the LLM.
                        logger.info(
                            f"High-confidence experience found "
                            f"(score={best.score:.2f}) — attempting replay"
                        )
                        replay_result = self._try_experience_replay(
                            best, goal, on_step=on_step
                        )
                        if replay_result:
                            # Save this replay as another experience
                            # (reinforces the pattern, updates step_count)
                            if exp_store:
                                try:
                                    from ultron.memory.experience_store import (
                                        distill_experience,
                                    )
                                    exp = distill_experience(
                                        goal=goal,
                                        summary=replay_result.summary,
                                        steps=replay_result.steps,
                                        success=True,
                                    )
                                    exp_store.save(exp)
                                except Exception:
                                    pass
                            return replay_result
                        logger.info(
                            "Experience replay failed — falling back to LLM loop"
                        )

                # Load hints for the normal LLM loop
                experience_hints = exp_store.recall_hints(goal)
                if experience_hints:
                    logger.info("Experience hints loaded for this task")
                    logger.debug(f"Hints:\n{experience_hints}")
            except Exception as e:
                logger.debug(f"Could not recall experience: {e}")

        while iterations < MAX_ITERATIONS:
            iterations += 1
            logger.debug(f"Iteration {iterations}")

            # ── Inter-iteration delay (rate-limit protection) ───────
            # Skip the delay on the very first call so startup feels instant.
            if iterations > 1 and LOOP_DELAY > 0:
                logger.debug(f"Sleeping {LOOP_DELAY}s before next API call")
                time.sleep(LOOP_DELAY)

            # ── Prune history before sending ────────────────────────
            # 1. Drop old screenshot images  (saves most tokens)
            # 2. Truncate old tool-result text (keeps context manageable)
            pruned = self._prune_old_screenshots(messages)
            pruned = self._prune_old_tool_results(
                pruned,
                keep_full=self._TOOL_RESULT_KEEP_FULL,
                trunc_len=self._TOOL_RESULT_TRUNC_LEN,
            )
            logger.debug(
                f"History: {len(messages)} msgs → {len(pruned)} after prune"
            )

            # ── Ask Claude what to do next ─────────────────────────
            # On the first iteration, PREPEND experience hints so they
            # appear BEFORE the tool-priority rules and are treated as
            # the highest-priority instructions, not a footnote.
            # On every iteration, also prepend any active loop alerts.
            system_prompt = ORCHESTRATOR_SYSTEM
            if iterations == 1 and experience_hints:
                system_prompt = experience_hints + "\n\n" + system_prompt

            # Build loop-alert block for any query root retried ≥ threshold
            loop_alerts = [
                (root, count) for root, count in query_retry_counts.items()
                if count >= LOOP_BREAK_THRESHOLD
            ]
            if loop_alerts:
                alert_lines = ["⚠️  LOOP DETECTED — MANDATORY STRATEGY CHANGE:"]
                for root, count in loop_alerts:
                    alert_lines.append(
                        f"  • Queries starting with '{root}' have been tried "
                        f"{count} times — this approach is BLOCKED. "
                        "Do NOT try any variation of it."
                    )
                alert_lines += [
                    "Required alternatives (pick one or more):",
                    "  1. browser_navigate to the target page DIRECTLY by URL",
                    "  2. browser_get_elements to discover what links exist",
                    "  3. browser_js — click by visible text: "
                    "[...document.querySelectorAll('a')]"
                    ".find(a=>a.textContent.includes('...')).click()",
                    "  4. vision_find with a MORE SPECIFIC query "
                    "(e.g. include location: 'PHP Intro in LEFT SIDEBAR')",
                    "",
                ]
                loop_alert_block = "\n".join(alert_lines) + "\n\n"
                system_prompt = loop_alert_block + system_prompt

            response = self._llm.call_with_tools(
                messages=pruned,
                tools=TOOLS,
                system=system_prompt,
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

                # ── Update loop-breaker counters ────────────────────
                if tool_name in ("vision_find", "ax_click", "ax_find"):
                    q = tool_input.get("query", "")
                    root = q.strip().lower().split()[0] if q.strip() else ""
                    if root:
                        query_retry_counts[root] = (
                            query_retry_counts.get(root, 0) + 1
                        )
                        count = query_retry_counts[root]
                        if count == LOOP_BREAK_THRESHOLD:
                            logger.warning(
                                f"Loop breaker triggered: query root '{root}' "
                                f"tried {count} times — injecting strategy alert"
                            )
                elif tool_name in ("browser_navigate", "browser_js",
                                   "browser_get_elements"):
                    # A different navigation strategy was used — reset all counts
                    # so past loops don't haunt unrelated future steps.
                    query_retry_counts.clear()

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
                # ── Save experience so future runs learn from this one ──
                if exp_store:
                    try:
                        from ultron.memory.experience_store import (
                            distill_experience, enhance_with_llm
                        )
                        experience = distill_experience(
                            goal=goal,
                            summary=summary,
                            steps=steps,
                            success=True,
                        )
                        # LLM-enhance the recipe for richer insights
                        # (catches context like "sidebar appears AFTER one nav click")
                        try:
                            experience = enhance_with_llm(
                                experience, steps, self._llm
                            )
                        except Exception as llm_e:
                            logger.debug(
                                f"LLM recipe enhancement skipped: {llm_e}"
                            )
                        exp_store.save(experience)
                        logger.info(
                            f"Experience saved: {len(experience.key_steps)} key steps, "
                            f"{len(experience.shortcuts)} shortcuts, "
                            f"{len(experience.antipatterns)} antipatterns"
                        )
                    except Exception as e:
                        logger.warning(f"Could not save experience: {e}")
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

        if name == "app_control":
            return self._tool_app_control(
                app=inputs["app"],
                action=inputs["action"],
            )

        if name == "get_current_url":
            return self._tool_get_current_url()

        if name == "zoom_region":
            return self._tool_zoom_region(
                inputs["x"], inputs["y"],
                inputs["width"], inputs["height"],
            )

        # ── Accessibility tools (macOS AX API — exact positioning) ───
        if name == "ax_list_elements":
            return self._tool_ax_list(
                inputs.get("app"), inputs.get("filter", "")
            )
        if name == "ax_find":
            return self._tool_ax_find(inputs["query"], inputs.get("app"))
        if name == "ax_click":
            return self._tool_ax_click(inputs["query"], inputs.get("app"))
        if name == "vision_find":
            return self._tool_vision_find(
                inputs["query"],
                click=inputs.get("click", False),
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

        # Step 2 — cap send width at 1280px.
        # Rationale: screenshots are the biggest token cost in the loop.
        # A 1792×1120 PNG was ~3-4 MB; JPEG at 1280px wide is ~150-250 KB —
        # a 15-20× reduction with no meaningful loss for UI recognition.
        # We track the scale factor so Claude still reads correct coordinates:
        # if the image is sent at 1280px but the logical space is 1792px,
        # Claude must multiply its x/y by (1792/1280 = 1.4) before clicking.
        # We tell Claude this explicitly in the coord_note.
        MAX_SEND_WIDTH = 1280
        send_w, send_h = logical_w, logical_h
        scale_factor = 1.0
        coord_note = ""

        if logical_w > MAX_SEND_WIDTH:
            scale_factor = MAX_SEND_WIDTH / logical_w
            send_w = MAX_SEND_WIDTH
            send_h = int(logical_h * scale_factor)
            img = img.resize((send_w, send_h), PILImage.LANCZOS)
            inv = 1.0 / scale_factor
            coord_note = (
                f" IMPORTANT: image sent at {send_w}×{send_h} but your "
                f"coordinate space is {logical_w}×{logical_h}. "
                f"Multiply any x/y you read from this image by {inv:.4f} "
                f"before using mouse_click / mouse_move."
            )

        # Step 3 — encode as JPEG (not PNG) for massive size reduction.
        # JPEG quality=72 gives excellent UI clarity at ~10× smaller than PNG.
        # Claude's vision API accepts image/jpeg natively.
        buf = io.BytesIO()
        # Convert RGBA → RGB if needed (JPEG doesn't support alpha channel)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=72, optimize=True)
        raw_bytes = buf.getvalue()
        b64 = base64.standard_b64encode(raw_bytes).decode()

        size_kb = len(raw_bytes) // 1024
        logger.debug(f"Screenshot encoded: {send_w}×{send_h} JPEG, {size_kb} KB")

        return [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64,
                },
            },
            {
                "type": "text",
                "text": (
                    f"Screenshot taken ({size_kb} KB). "
                    f"Coordinate space: {logical_w}×{logical_h}px logical "
                    f"(use these values directly for mouse_click / mouse_move)."
                    f"{coord_note}"
                ),
            },
        ]

    # ── Accessibility tool accessor ───────────────────────────────────────────

    def _get_ax(self):
        """Lazy-init AccessibilityTool with training log dir wired in."""
        if not hasattr(self, "_ax_tool") or self._ax_tool is None:
            from ultron.tools.accessibility_tool import AccessibilityTool
            from ultron.config import DATA_DIR
            log_dir = str(Path(DATA_DIR) / "training_data")
            self._ax_tool = AccessibilityTool(training_log_dir=log_dir)
        return self._ax_tool

    def _tool_ax_list(self, app: str = None, filter_text: str = "") -> str:
        """List interactive elements in an app via the AX API."""
        ax = self._get_ax()
        if not ax.is_available():
            return ax.availability_message()
        return ax.list_elements(app=app, filter_text=filter_text, interactive_only=True)

    def _tool_ax_find(self, query: str, app: str = None) -> str:
        """Find one element by description and return its exact position."""
        ax = self._get_ax()
        if not ax.is_available():
            return ax.availability_message()
        result = ax.find(query, app=app)
        if not result.success:
            return f"Element not found: {result.error}"
        elem = result.element
        cx, cy = elem.centre
        lines = [
            f"Found: {elem}",
            f"Centre: ({cx}, {cy})  — use mouse_click(x={cx}, y={cy}) to click it",
        ]
        if len(result.matches) > 1:
            lines.append(f"\nOther candidates ({len(result.matches)-1}):")
            for m in result.matches[1:4]:
                lines.append(f"  {m}")
        return "\n".join(lines)

    def _tool_ax_click(self, query: str, app: str = None) -> str:
        """Find an element by description and click it via the AX API."""
        ax = self._get_ax()
        if not ax.is_available():
            return ax.availability_message()

        # Take a screenshot first so we have a path to log with training data
        screenshot_path = None
        try:
            screen = self._get_screen()
            sr = screen.screenshot()
            if sr.success:
                screenshot_path = sr.output
        except Exception:
            pass

        success, message = ax.click(query, app=app, screenshot_path=screenshot_path)
        if not success:
            return (
                f"ax_click failed: {message}\n"
                f"Fallback: try ax_list_elements(filter='{query[:20]}') to see "
                f"available elements, then ax_click with the exact label shown."
            )
        return message

    # ── Vision (OmniParser) ───────────────────────────────────────────────────

    def _get_vision_service(self):
        """Lazy-init the VisionService singleton."""
        if self._vision_service is None:
            from ultron.vision import get_vision_service
            from ultron.config import DATA_DIR
            model_dir = Path(DATA_DIR) / "models" / "omniparser"
            self._vision_service = get_vision_service(model_dir=model_dir)
        return self._vision_service

    def _tool_vision_find(self, query: str, click: bool = False) -> str:
        """Find a UI element with OmniParser and optionally click it."""
        svc = self._get_vision_service()

        if not svc.is_any_available():
            return (
                "vision_find unavailable: OmniParser models not installed.\n"
                "Install: pip install torch ultralytics transformers huggingface_hub\n"
                "Models (~1.2 GB) will auto-download from HuggingFace on first use."
            )

        # Take a fresh screenshot — MUST resize to logical resolution so that
        # OmniParser bbox coordinates match pyautogui's click coordinate space.
        # On Retina/HiDPI displays the raw screenshot is 2× physical pixels
        # (e.g. 3584×2240) but pyautogui uses logical pixels (e.g. 1792×1120).
        try:
            import pyautogui
            from PIL import Image as PILImage
            logical_w, logical_h = pyautogui.size()
            screen = self._get_screen()
            sr = screen.screenshot()
            if not sr.success:
                return f"vision_find: screenshot failed — {sr.error}"
            img = PILImage.open(sr.output).convert("RGB")
            # Rescale physical → logical so element coordinates are click-ready
            if img.width != logical_w or img.height != logical_h:
                logger.debug(
                    f"vision_find: rescaling screenshot from "
                    f"{img.width}×{img.height} → {logical_w}×{logical_h} (logical px)"
                )
                img = img.resize((logical_w, logical_h), PILImage.LANCZOS)
        except Exception as e:
            return f"vision_find: could not capture screenshot — {e}"

        if click:
            # find + click in one call
            import pyautogui
            success, msg = svc.find_element_and_click(
                img, query, click_fn=pyautogui.click
            )
            return msg if success else f"vision_find failed: {msg}"
        else:
            # find only — return position info
            result = svc.find_element(img, query)
            if not result.success or result.element is None:
                return (
                    f"vision_find: no element matched '{query}'.\n"
                    f"Error: {result.error}\n"
                    f"Tip: try a more specific description or take a screenshot first."
                )
            el = result.element
            cx, cy = el.centre
            return (
                f"Found '{query}' → [{el.role}] '{el.label}' "
                f"at centre=({cx},{cy}), bbox=({el.x},{el.y},{el.width},{el.height}), "
                f"confidence={el.confidence:.2f} [{el.provider}]. "
                f"Call mouse_click({cx}, {cy}) to click it, "
                f"or use vision_find('{query}', click=true) to find+click in one step."
            )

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

    # ── Confidence threshold for experience replay ─────────────────────────────
    # Score must exceed this to skip the LLM and replay steps directly.
    # 0.75 = "very similar goal" — safe to replay without re-reasoning.
    REPLAY_CONFIDENCE_THRESHOLD = 0.75

    # ── Step string parser ─────────────────────────────────────────────────────

    @staticmethod
    def _parse_step_str(step: str) -> tuple[str, dict] | None:
        """Parse a key_step string into (tool_name, inputs_dict).

        Handles the formats produced by distill_experience() and enhance_with_llm():
          browser_navigate(https://example.com)
          app_control(Google Chrome, open)
          vision_find('query text', click=true)
          ax_click('query text')
          mouse_click(x, y)
          screenshot()
          wait(2)
          get_current_url()

        Returns None if the format is unrecognised — caller should abort replay.
        """
        import re
        s = step.strip()

        # screenshot() / get_current_url()  — no args
        if re.match(r"^screenshot\(\s*\)$", s, re.I):
            return "screenshot", {}
        if re.match(r"^get_current_url\(\s*\)$", s, re.I):
            return "get_current_url", {}

        # wait(N)
        m = re.match(r"^wait\(\s*([0-9.]+)\s*\)$", s, re.I)
        if m:
            return "wait", {"seconds": float(m.group(1))}

        # browser_navigate(url_or_query)
        m = re.match(r"^browser_navigate\((.+)\)$", s, re.I)
        if m:
            url = m.group(1).strip().strip("'\"")
            return "browser_navigate", {"url_or_query": url}

        # app_control(App Name, action)
        m = re.match(r"^app_control\(([^,]+),\s*(\w+)\)$", s, re.I)
        if m:
            return "app_control", {
                "app": m.group(1).strip().strip("'\""),
                "action": m.group(2).strip().lower(),
            }

        # vision_find('query'[, click=true/false])
        m = re.match(
            r"^vision_find\(\s*['\"](.+?)['\"]\s*(?:,\s*click\s*=\s*(true|false))?\s*\)$",
            s, re.I,
        )
        if m:
            return "vision_find", {
                "query": m.group(1),
                "click": (m.group(2) or "false").lower() == "true",
            }

        # ax_click('query') / ax_find('query')
        m = re.match(r"^(ax_click|ax_find)\(\s*['\"](.+?)['\"]\s*\)$", s, re.I)
        if m:
            return m.group(1).lower(), {"query": m.group(2)}

        # mouse_click(x, y)
        m = re.match(r"^mouse_click\(\s*(\d+)\s*,\s*(\d+)\s*\)$", s, re.I)
        if m:
            return "mouse_click", {"x": int(m.group(1)), "y": int(m.group(2))}

        return None  # unrecognised format

    # ── Built-in recipe matching ───────────────────────────────────────────────

    def _try_builtin_recipe(
        self, goal: str, on_step=None
    ) -> "OrchestratorResult | None":
        """Match goal against the built-in recipe library and execute if found.

        Returns an OrchestratorResult if a recipe matched and all steps
        succeeded, or None to signal the caller to fall back to LLM.
        """
        goal_lower = goal.lower().strip()
        matched_recipe = None

        for recipe in _BUILTIN_RECIPES:
            matched_kw = next(
                (kw for kw in recipe["keywords"] if kw in goal_lower), None
            )
            if matched_kw is None:
                continue

            # Reject if the goal has significant text BEYOND the keyword.
            # Simple goals  → match:   "open chrome", "open chrome please"
            # Multi-step    → skip:    "open chrome and close it"
            #                          "open chrome, go to linkedin and apply"
            import re as _re
            remaining = goal_lower.replace(matched_kw, "").strip(" .,;-")
            _connectors = _re.compile(
                r"\b(and|then|also|but|after|before|go|navigate|search|"
                r"find|apply|fill|click|open|close|quit|launch|start)\b"
            )
            if len(remaining) > 8 or _connectors.search(remaining):
                logger.debug(
                    f"Built-in recipe '{matched_kw}' skipped — "
                    f"goal has extra content: '{remaining[:60]}'"
                )
                continue

            matched_recipe = recipe
            break

        if not matched_recipe:
            return None

        logger.info(
            f"Built-in recipe matched for: '{goal}' "
            f"(keywords={matched_recipe['keywords'][:2]})"
        )
        steps = []
        for tool_name, inputs in matched_recipe["steps"]:
            try:
                result = self._execute_tool(tool_name, inputs)
            except Exception as exc:
                logger.warning(f"Built-in recipe step failed: {tool_name}({inputs}) → {exc}")
                return None  # fall back to LLM

            step = {
                "tool": tool_name, "input": inputs,
                "output": str(result) if isinstance(result, str) else "[image]",
                "error": None,
            }
            steps.append(step)
            if on_step:
                on_step(step)

            # Hard failure → abort recipe, let LLM handle it
            if isinstance(result, str) and any(
                w in result.lower()
                for w in ("failed", "error:", "fall back", "not supported")
            ):
                logger.warning(f"Built-in recipe step returned failure: {result[:100]}")
                return None

        # Optional verification step
        verify = matched_recipe.get("verify")
        if verify:
            v_tool, v_inputs, expected = verify
            try:
                v_result = str(self._execute_tool(v_tool, v_inputs))
                if expected.lower() not in v_result.lower():
                    logger.warning(
                        f"Built-in recipe verification failed: "
                        f"expected '{expected}' in '{v_result[:80]}'"
                    )
                    return None  # something went wrong, fall back to LLM
            except Exception as exc:
                logger.debug(f"Built-in recipe verification error (ignored): {exc}")

        summary = f"Done — completed via built-in recipe ({len(steps)} step(s))."
        logger.info(summary)
        return OrchestratorResult(
            goal=goal, summary=summary, steps=steps,
            success=True, iterations=len(steps),
        )

    # ── Experience replay ──────────────────────────────────────────────────────

    def _try_experience_replay(
        self,
        experience: "TaskExperience",
        goal: str,
        on_step=None,
    ) -> "OrchestratorResult | None":
        """Replay a past successful experience without calling the LLM.

        Parses each key_step string, executes it via _execute_tool, and
        verifies the result.  Returns None at the first unparseable or
        failed step so the caller can fall back to the full LLM loop.

        Why this works
        --------------
        A high-confidence experience (score > REPLAY_CONFIDENCE_THRESHOLD)
        means "we've done essentially this same task before and know
        exactly what tool sequence works".  Re-reasoning with the LLM
        would risk picking a DIFFERENT (possibly worse) path.  Direct
        replay is faster, cheaper, and more reliable for known tasks.
        """
        logger.info(
            f"Attempting experience replay "
            f"(score={experience.score:.2f}, steps={len(experience.key_steps)})"
        )

        if not experience.key_steps:
            logger.debug("No key_steps in experience — skipping replay")
            return None

        steps = []
        for raw_step in experience.key_steps:
            parsed = self._parse_step_str(raw_step)
            if parsed is None:
                logger.info(
                    f"Could not parse step '{raw_step}' — aborting replay, "
                    "falling back to LLM"
                )
                return None

            tool_name, inputs = parsed
            logger.info(f"Replay step: {tool_name}({inputs})")

            try:
                result = self._execute_tool(tool_name, inputs)
            except Exception as exc:
                logger.warning(f"Replay step raised: {exc} — falling back to LLM")
                return None

            step = {
                "iteration": len(steps) + 1,
                "tool": tool_name,
                "input": inputs,
                "output": str(result) if isinstance(result, str) else "[image]",
                "error": None,
            }
            steps.append(step)
            if on_step:
                on_step(step)

            # Failure detection: if result text says it failed, abort replay
            if isinstance(result, str) and any(
                w in result.lower()
                for w in ("failed", "error:", "not found", "fall back",
                          "not supported", "timed out")
            ):
                logger.warning(
                    f"Replay step returned failure indicator: '{result[:120]}' "
                    "— falling back to LLM"
                )
                return None

            # Brief pause between steps (matches normal ReAct loop pacing)
            time.sleep(0.8)

        summary = (
            f"Done — completed via experience replay "
            f"({len(steps)} steps, no LLM calls needed)."
        )
        logger.info(summary)
        return OrchestratorResult(
            goal=goal, summary=summary, steps=steps,
            success=True, iterations=len(steps),
        )

    # ── App name → process/executable lookup (Windows needs this) ─────────────
    # Maps friendly app names to their Windows process name (Task Manager name).
    # macOS and Linux use the display name directly so this is Windows-only.
    _WIN_PROCESS_MAP: dict[str, str] = {
        "google chrome":  "chrome.exe",
        "chrome":         "chrome.exe",
        "firefox":        "firefox.exe",
        "safari":         "safari.exe",
        "edge":           "msedge.exe",
        "microsoft edge": "msedge.exe",
        "vs code":        "Code.exe",
        "vscode":         "Code.exe",
        "visual studio code": "Code.exe",
        "spotify":        "Spotify.exe",
        "slack":          "slack.exe",
        "discord":        "Discord.exe",
        "zoom":           "Zoom.exe",
        "teams":          "Teams.exe",
        "microsoft teams":"Teams.exe",
        "notepad":        "notepad.exe",
        "notepad++":      "notepad++.exe",
        "word":           "WINWORD.EXE",
        "microsoft word": "WINWORD.EXE",
        "excel":          "EXCEL.EXE",
        "microsoft excel":"EXCEL.EXE",
        "powerpoint":     "POWERPNT.EXE",
        "outlook":        "OUTLOOK.EXE",
        "explorer":       "explorer.exe",
        "file explorer":  "explorer.exe",
        "terminal":       "wt.exe",          # Windows Terminal
        "cmd":            "cmd.exe",
        "powershell":     "powershell.exe",
        "calculator":     "Calculator.exe",
        "paint":          "mspaint.exe",
        "vlc":            "vlc.exe",
        "obs":            "obs64.exe",
        "figma":          "Figma.exe",
        "notion":         "Notion.exe",
        "1password":      "1Password.exe",
    }

    # Linux command names (how to launch/kill on Linux)
    _LINUX_CMD_MAP: dict[str, str] = {
        "google chrome":  "google-chrome",
        "chrome":         "google-chrome",
        "chromium":       "chromium-browser",
        "firefox":        "firefox",
        "vs code":        "code",
        "vscode":         "code",
        "visual studio code": "code",
        "spotify":        "spotify",
        "slack":          "slack",
        "discord":        "discord",
        "zoom":           "zoom",
        "teams":          "teams",
        "vlc":            "vlc",
        "gimp":           "gimp",
        "obs":            "obs",
    }

    def _tool_app_control(self, app: str, action: str) -> str:
        """Cross-platform open / close / focus / check for any application.

        Strategy (tried in order, returns on first success):
          macOS   → AppleScript  (most reliable, no permissions needed)
          Windows → shell commands (start / taskkill / tasklist)
          Linux   → subprocess (xdg-open / pkill / pgrep)

        If every platform-native attempt fails, returns a descriptive error
        so the orchestrator can fall back to the screenshot + keyboard approach.
        """
        import subprocess

        os_name = platform.system()
        app_lower = app.strip().lower()

        # ── Helper: run a shell command, return (ok, stdout, stderr) ──────
        def _run(cmd: list[str] | str, shell: bool = False, timeout: int = 10):
            try:
                r = subprocess.run(
                    cmd, shell=shell, capture_output=True,
                    text=True, timeout=timeout,
                )
                return r.returncode == 0, r.stdout.strip(), r.stderr.strip()
            except subprocess.TimeoutExpired:
                return False, "", "timeout"
            except Exception as exc:
                return False, "", str(exc)

        # ══════════════════════════════════════════════════════════════════
        # macOS — AppleScript handles every action cleanly
        # ══════════════════════════════════════════════════════════════════
        if os_name == "Darwin":
            if action == "open":
                script = f'tell application "{app}" to activate'
            elif action == "close":
                script = f'tell application "{app}" to quit'
            elif action == "focus":
                script = f'tell application "{app}" to activate'
            elif action == "check":
                script = (
                    f'tell application "System Events" to '
                    f'(name of processes) contains "{app}"'
                )
            else:
                return f"app_control: unknown action '{action}'"

            ok, out, err = _run(["osascript", "-e", script])
            if ok or (action == "check" and out in ("true", "false")):
                if action == "check":
                    running = out == "true"
                    return f"{app} is {'running' if running else 'not running'}."
                return f"{app}: {action} succeeded."

            # AppleScript failed — log and return error for fallback
            logger.warning(f"app_control macOS failed ({app} {action}): {err}")
            return (
                f"app_control: native command failed for '{app}' ({action}). "
                f"Reason: {err or 'unknown'}. "
                "Fall back to screenshot + keyboard approach."
            )

        # ══════════════════════════════════════════════════════════════════
        # Windows — start / taskkill / tasklist
        # ══════════════════════════════════════════════════════════════════
        elif os_name == "Windows":
            # Resolve process name for kill/check
            proc = self._WIN_PROCESS_MAP.get(app_lower, app.replace(" ", "") + ".exe")

            if action in ("open", "focus"):
                # `start` launches by display name (works for registered apps)
                ok, out, err = _run(f'start "" "{app}"', shell=True)
                if ok:
                    return f"{app}: opened."
                # Fallback: try launching the exe directly
                ok, out, err = _run(f'"{proc}"', shell=True)
                if ok:
                    return f"{app}: opened via {proc}."
                logger.warning(f"app_control Windows open failed: {err}")
                return (
                    f"app_control: could not open '{app}'. "
                    "Fall back to screenshot + keyboard approach."
                )

            elif action == "close":
                ok, out, err = _run(
                    ["taskkill", "/IM", proc, "/F"], timeout=8
                )
                if ok:
                    return f"{app}: closed (killed {proc})."
                logger.warning(f"app_control Windows close failed: {err}")
                return (
                    f"app_control: could not close '{app}' (tried {proc}). "
                    "Fall back to screenshot + keyboard approach."
                )

            elif action == "check":
                ok, out, err = _run(
                    ["tasklist", "/FI", f"IMAGENAME eq {proc}", "/NH"]
                )
                running = proc.lower() in out.lower()
                return f"{app} is {'running' if running else 'not running'}."

            return f"app_control: unknown action '{action}'"

        # ══════════════════════════════════════════════════════════════════
        # Linux — xdg-open / pkill / pgrep
        # ══════════════════════════════════════════════════════════════════
        elif os_name == "Linux":
            cmd_name = self._LINUX_CMD_MAP.get(app_lower, app_lower.replace(" ", "-"))

            if action in ("open", "focus"):
                # Try the resolved command name first, then xdg-open
                ok, _, err = _run([cmd_name], timeout=3)
                if not ok:
                    ok, _, err = _run(["xdg-open", app], timeout=3)
                if ok:
                    return f"{app}: opened."
                logger.warning(f"app_control Linux open failed: {err}")
                return (
                    f"app_control: could not open '{app}'. "
                    "Fall back to screenshot + keyboard approach."
                )

            elif action == "close":
                ok, _, err = _run(["pkill", "-f", cmd_name])
                if ok:
                    return f"{app}: closed."
                logger.warning(f"app_control Linux close failed: {err}")
                return (
                    f"app_control: could not close '{app}'. "
                    "Fall back to screenshot + keyboard approach."
                )

            elif action == "check":
                ok, out, _ = _run(["pgrep", "-f", cmd_name])
                running = bool(out.strip())
                return f"{app} is {'running' if running else 'not running'}."

            return f"app_control: unknown action '{action}'"

        else:
            return (
                f"app_control: unsupported OS '{os_name}'. "
                "Fall back to screenshot + keyboard approach."
            )

    def _tool_get_current_url(self, browser: str = "Google Chrome") -> str:
        """Return the URL currently loaded in the frontmost browser tab.

        Uses AppleScript on macOS to read the active tab URL from Chrome
        (or any other supported browser).  This lets the orchestrator
        discover the exact deep URL after a multi-step navigation, so it
        can store it as a shortcut in the experience record and skip the
        same navigation on the next run.
        """
        import subprocess

        if platform.system() != "Darwin":
            return "get_current_url: only supported on macOS (uses AppleScript)."

        script = f'''
tell application "{browser}"
    if (count of windows) = 0 then return "error: no browser window open"
    return URL of active tab of front window
end tell
'''
        try:
            r = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=8,
            )
            url = r.stdout.strip()
            if r.returncode != 0 or not url:
                err = r.stderr.strip() or "no output"
                return f"get_current_url: could not read URL ({err})"
            logger.info(f"get_current_url → {url}")
            return f"Current URL: {url}"
        except subprocess.TimeoutExpired:
            return "get_current_url: AppleScript timed out — browser may be busy"
        except Exception as e:
            return f"get_current_url: {e}"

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
