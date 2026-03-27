"""Discovery loop — LLM vision loop for tasks with no matching skill.

Single Responsibility: Figures out HOW to do an unknown task using vision.
Key optimization: screenshots taken ONLY at decision points, not every step.
Every successful discovery is saved as a new skill for instant future replay.

Decision point = after an action that changes screen state significantly:
  - Opening an app
  - Navigating to a new page/window
  - Submitting a form
  NOT after typing individual characters or pressing modifier keys.
"""

import base64
import logging
import time
import uuid
from pathlib import Path
from typing import Optional

from ultron.models import ActionStep, SkillDefinition, VisionTaskResult
from ultron.config import UltronConfig
from ultron.llm.base import LLMProvider

logger = logging.getLogger(__name__)

# Actions that change screen state and need a verification screenshot after
_CHECKPOINT_ACTIONS = {
    ("keyboard", "hotkey"),
    ("keyboard", "press_key"),
    ("mouse", "click"),
    ("mouse", "double_click"),
}

# Maximum steps before giving up
_MAX_STEPS = 25

# Prompt sent to vision LLM at each decision point
_VISION_PROMPT = """You are controlling a computer to complete a task. Look at the screenshot and decide the SINGLE next action.

Task: {task}
Steps completed so far: {steps_so_far}
Goal: {goal_state}

Available actions (reply with EXACTLY one):
- KEYBOARD_HOTKEY keys="cmd+space"          → press a keyboard shortcut
- KEYBOARD_TYPE text="hello world"          → type text
- KEYBOARD_PRESS key="enter"                → press a single key (enter/tab/escape/etc)
- MOUSE_CLICK x=500 y=300                   → left click at coordinates
- MOUSE_DOUBLE_CLICK x=500 y=300            → double click
- MOUSE_RIGHT_CLICK x=500 y=300            → right click
- WAIT ms=1000                              → wait for something to load
- DONE reason="task completed"             → task is finished
- FAIL reason="cannot complete because..." → task is impossible

Rules:
- Look carefully at what's visible. Use EXACT coordinates from the screenshot.
- Only one action per response. No explanation, just the action line.
- After opening apps/windows, use WAIT to let them load before continuing.
- If you see a search bar that needs text, use MOUSE_CLICK on it first, then KEYBOARD_TYPE.

Reply with exactly one action line, nothing else."""

_GOAL_DETECTION_PROMPT = """Task: {task}

Look at this screenshot. Has the task been completed successfully?
Reply with exactly:
SUCCESS: [brief reason]
or
NOT YET: [what still needs to be done]"""


class DiscoveryLoop:
    """Discovers how to complete unknown tasks using LLM vision.

    The key insight is that screenshots are expensive (LLM API call).
    We minimize them by only taking screenshots at *decision points* —
    moments where the screen state likely changed and we need to see
    what happened before deciding the next action.

    After a successful discovery, the entire action sequence is saved
    as a SkillDefinition for instant future replay.
    """

    def __init__(self, llm: LLMProvider):
        self._llm = llm
        logger.info("DiscoveryLoop initialized")

    def run(
        self,
        task: str,
        max_steps: int = _MAX_STEPS,
    ) -> tuple[VisionTaskResult, Optional[SkillDefinition]]:
        """Run the discovery loop to complete an unknown task.

        Args:
            task: Natural language task description.
            max_steps: Maximum steps before giving up.

        Returns:
            Tuple of (VisionTaskResult, SkillDefinition if successful).
            The SkillDefinition can be saved to the library for future use.
        """
        start_time = time.time()
        recorded_steps: list[ActionStep] = []
        steps_taken = 0
        final_screenshot = None

        logger.info(f"Starting discovery for task: '{task}'")

        # Take initial screenshot to see current state
        initial_screenshot = self._take_screenshot("initial")
        if not initial_screenshot:
            return VisionTaskResult(
                task=task,
                success=False,
                error="Could not take initial screenshot. Is pyautogui installed?",
            ), None

        current_screenshot = initial_screenshot

        while steps_taken < max_steps:
            # Ask LLM: what is the next single action?
            action_line = self._decide_next_action(
                task=task,
                screenshot_path=current_screenshot,
                steps_so_far=steps_taken,
                recorded_steps=recorded_steps,
            )

            if not action_line:
                logger.warning("LLM returned no action")
                break

            logger.info(f"Step {steps_taken + 1}: {action_line}")

            # Parse the action
            parsed = self._parse_action_line(action_line)
            if parsed is None:
                logger.warning(f"Could not parse action: {action_line}")
                break

            # Check for terminal states
            if parsed["type"] == "DONE":
                duration = int((time.time() - start_time) * 1000)
                skill = self._build_skill(task, recorded_steps)
                return VisionTaskResult(
                    task=task,
                    success=True,
                    steps_taken=steps_taken,
                    duration_ms=duration,
                    screenshot_path=final_screenshot,
                    newly_learned=True,
                ), skill

            if parsed["type"] == "FAIL":
                reason = parsed.get("reason", "Unknown reason")
                duration = int((time.time() - start_time) * 1000)
                logger.warning(f"Discovery loop gave up: {reason}")
                return VisionTaskResult(
                    task=task,
                    success=False,
                    steps_taken=steps_taken,
                    duration_ms=duration,
                    error=reason,
                ), None

            # Execute the action
            action_step = self._parsed_to_action_step(parsed)
            exec_success = self._execute_action(action_step)
            steps_taken += 1

            if exec_success:
                recorded_steps.append(action_step)

            # Only take a screenshot at decision points (not after every keystroke)
            needs_screenshot = (
                (action_step.tool, action_step.action) in _CHECKPOINT_ACTIONS
                or parsed["type"] == "WAIT"
            )

            if needs_screenshot:
                # Wait for UI to settle before screenshotting
                wait_ms = parsed.get("ms", 500) if parsed["type"] == "WAIT" else 800
                time.sleep(wait_ms / 1000)

                screenshot = self._take_screenshot(f"step_{steps_taken}")
                if screenshot:
                    current_screenshot = screenshot
                    final_screenshot = screenshot

                    # Check if task is done after significant state changes
                    if steps_taken > 2 and self._check_completion(task, screenshot):
                        duration = int((time.time() - start_time) * 1000)
                        skill = self._build_skill(task, recorded_steps)
                        logger.info(
                            f"Task completed via vision check in {duration}ms, "
                            f"{steps_taken} steps, {self._count_screenshots()} screenshots"
                        )
                        return VisionTaskResult(
                            task=task,
                            success=True,
                            steps_taken=steps_taken,
                            duration_ms=duration,
                            screenshot_path=final_screenshot,
                            newly_learned=True,
                        ), skill
            else:
                # Non-checkpoint action: small pause, no screenshot
                time.sleep(action_step.wait_after_ms / 1000)

        duration = int((time.time() - start_time) * 1000)
        logger.warning(f"Discovery loop hit max_steps={max_steps}")
        return VisionTaskResult(
            task=task,
            success=False,
            steps_taken=steps_taken,
            duration_ms=duration,
            error=f"Did not complete within {max_steps} steps",
        ), None

    def _decide_next_action(
        self,
        task: str,
        screenshot_path: str,
        steps_so_far: int,
        recorded_steps: list[ActionStep],
    ) -> Optional[str]:
        """Ask the vision LLM what the next action should be.

        Args:
            task: The overall task.
            screenshot_path: Path to current screenshot.
            steps_so_far: Number of steps already taken.
            recorded_steps: Steps taken so far (for context).

        Returns:
            Raw action line string from LLM, or None on failure.
        """
        image_b64 = self._encode_screenshot(screenshot_path)
        if not image_b64:
            return None

        steps_summary = ", ".join(
            f"{s.action}({s.params})" for s in recorded_steps[-5:]
        ) or "none yet"

        prompt = _VISION_PROMPT.format(
            task=task,
            steps_so_far=steps_so_far,
            goal_state=f"Complete: {task}",
        )

        try:
            # Use vision-capable LLM call
            response = self._llm.generate_with_image(
                prompt=prompt,
                image_b64=image_b64,
                image_media_type="image/png",
            )
            return response.strip().split("\n")[0].strip()
        except AttributeError:
            # LLM doesn't support vision — fall back to text-only with description
            logger.warning(
                "LLM does not support vision. Using text-only fallback. "
                "For best results, use Claude (claude-sonnet-4-20250514) with vision."
            )
            return self._text_only_fallback(task, steps_so_far, recorded_steps)
        except Exception as e:
            logger.error(f"Vision LLM call failed: {e}")
            return None

    def _text_only_fallback(
        self, task: str, steps_taken: int, recorded_steps: list[ActionStep]
    ) -> Optional[str]:
        """Text-only fallback for LLMs without vision support.

        Generates the most likely next step based on task description alone.
        Less accurate than vision but works with Ollama/non-vision models.

        Args:
            task: The task description.
            steps_taken: Steps completed so far.
            recorded_steps: Steps recorded so far.

        Returns:
            Action line string.
        """
        steps_summary = [f"{s.action}({s.params})" for s in recorded_steps]
        prompt = (
            f"You are controlling a Mac computer to complete a task.\n\n"
            f"Task: {task}\n"
            f"Steps completed: {steps_summary or 'none'}\n\n"
            f"What is the SINGLE next action? Reply with exactly one action line:\n"
            f'KEYBOARD_HOTKEY keys="cmd+space"  (open Spotlight)\n'
            f'KEYBOARD_TYPE text="Google Chrome"\n'
            f'KEYBOARD_PRESS key="enter"\n'
            f'MOUSE_CLICK x=500 y=300\n'
            f'WAIT ms=1000\n'
            f'DONE reason="completed"\n'
            f'FAIL reason="cannot complete"\n\n'
            f"Reply with just the action line, nothing else."
        )
        try:
            return self._llm.generate(prompt=prompt).strip().split("\n")[0].strip()
        except Exception as e:
            logger.error(f"Text fallback failed: {e}")
            return None

    def _check_completion(self, task: str, screenshot_path: str) -> bool:
        """Check if the task appears complete based on the current screenshot.

        Only called after checkpoint actions to avoid wasting LLM calls.

        Args:
            task: The task description.
            screenshot_path: Path to current screenshot.

        Returns:
            True if task appears complete.
        """
        image_b64 = self._encode_screenshot(screenshot_path)
        if not image_b64:
            return False

        prompt = _GOAL_DETECTION_PROMPT.format(task=task)

        try:
            response = self._llm.generate_with_image(
                prompt=prompt,
                image_b64=image_b64,
                image_media_type="image/png",
            )
            return response.strip().upper().startswith("SUCCESS")
        except (AttributeError, Exception):
            return False

    def _execute_action(self, step: ActionStep) -> bool:
        """Execute a single action step via the tool registry.

        Args:
            step: The action step to execute.

        Returns:
            True if successful.
        """
        try:
            from ultron.tools import execute_tool
            result = execute_tool(step.tool, action=step.action, **step.params)
            return result.success
        except Exception as e:
            logger.error(f"Action execution error: {e}")
            return False

    def _take_screenshot(self, label: str = "") -> Optional[str]:
        """Take a screenshot and return its file path.

        Args:
            label: Label for the filename.

        Returns:
            Path to screenshot file, or None on failure.
        """
        try:
            from ultron.tools import execute_tool
            screenshot_dir = Path(UltronConfig.TOOLS_SCREENSHOT_DIR)
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            ts = int(time.time())
            path = str(screenshot_dir / f"discovery_{label}_{ts}.png")
            result = execute_tool("screen", action="screenshot", save_path=path)
            if result.success:
                self._screenshot_count = getattr(self, "_screenshot_count", 0) + 1
                return path
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
        return None

    def _count_screenshots(self) -> int:
        """Return how many screenshots were taken this run."""
        return getattr(self, "_screenshot_count", 0)

    def _encode_screenshot(self, path: str) -> Optional[str]:
        """Read and base64-encode a screenshot for the vision API.

        Args:
            path: Path to the PNG file.

        Returns:
            Base64-encoded string, or None on failure.
        """
        try:
            return base64.standard_b64encode(Path(path).read_bytes()).decode()
        except Exception as e:
            logger.error(f"Failed to encode screenshot: {e}")
            return None

    def _parse_action_line(self, line: str) -> Optional[dict]:
        """Parse a raw action line from the LLM into a structured dict.

        Handles formats like:
            KEYBOARD_HOTKEY keys="cmd+space"
            MOUSE_CLICK x=500 y=300
            KEYBOARD_TYPE text="hello world"
            WAIT ms=1000
            DONE reason="completed"

        Args:
            line: Raw action line string.

        Returns:
            Parsed dict with 'type' and action-specific keys, or None.
        """
        line = line.strip()
        if not line:
            return None

        parts = line.split(None, 1)
        action_type = parts[0].upper()
        args_str = parts[1] if len(parts) > 1 else ""

        params = self._parse_params(args_str)
        params["type"] = action_type
        return params

    def _parse_params(self, args_str: str) -> dict:
        """Parse key="value" or key=value pairs from a string.

        Args:
            args_str: String of parameters.

        Returns:
            Dict of parsed parameters.
        """
        import re
        params = {}
        # Match key="value" or key=value
        pattern = re.compile(r'(\w+)="([^"]*?)"|(\w+)=(\S+)')
        for m in pattern.finditer(args_str):
            if m.group(1):
                key, value = m.group(1), m.group(2)
            else:
                key, value = m.group(3), m.group(4)
            # Convert numeric values
            try:
                params[key] = int(value)
            except ValueError:
                try:
                    params[key] = float(value)
                except ValueError:
                    params[key] = value
        return params

    def _parsed_to_action_step(self, parsed: dict) -> ActionStep:
        """Convert a parsed action dict to an ActionStep.

        Args:
            parsed: Dict from _parse_action_line.

        Returns:
            ActionStep ready for execution and recording.
        """
        action_type = parsed["type"]

        mapping = {
            "KEYBOARD_HOTKEY":      ("keyboard", "hotkey",       ["keys"],         True),
            "KEYBOARD_TYPE":        ("keyboard", "type_text",     ["text"],         False),
            "KEYBOARD_PRESS":       ("keyboard", "press_key",     ["key"],          True),
            "MOUSE_CLICK":          ("mouse",    "click",         ["x", "y"],       True),
            "MOUSE_DOUBLE_CLICK":   ("mouse",    "double_click",  ["x", "y"],       True),
            "MOUSE_RIGHT_CLICK":    ("mouse",    "right_click",   ["x", "y"],       True),
            "WAIT":                 ("wait",     "wait",          ["ms"],           False),
        }

        if action_type not in mapping:
            # Unknown — treat as a wait
            return ActionStep(
                tool="wait", action="wait",
                params={"ms": 500},
                wait_after_ms=500,
                checkpoint=False,
                description=f"unknown: {action_type}",
            )

        tool, action, param_keys, is_checkpoint = mapping[action_type]
        params = {k: parsed[k] for k in param_keys if k in parsed}

        # Determine wait time
        if action_type == "WAIT":
            wait_ms = parsed.get("ms", 1000)
        elif is_checkpoint:
            wait_ms = 600
        else:
            wait_ms = 100

        desc = f"{action_type.lower().replace('_', ' ')}: {params}"

        return ActionStep(
            tool=tool,
            action=action,
            params=params,
            wait_after_ms=wait_ms,
            checkpoint=is_checkpoint,
            description=desc,
        )

    def _build_skill(
        self, task: str, steps: list[ActionStep]
    ) -> Optional[SkillDefinition]:
        """Build a SkillDefinition from a successful discovery run.

        Args:
            task: The task description (becomes the skill's trigger).
            steps: The sequence of steps that completed the task.

        Returns:
            A new SkillDefinition, ready to be saved to the library.
        """
        if not steps:
            return None

        # Derive a name from the task
        name = "_".join(task.lower().split()[:4]).replace("-", "_")
        name = "".join(c for c in name if c.isalnum() or c == "_")

        # Detect domain
        task_lower = task.lower()
        if any(w in task_lower for w in ["chrome", "browser", "http", "www", ".com", "search"]):
            domain = "browser"
        elif any(w in task_lower for w in ["finder", "folder", "file", "open"]):
            domain = "system"
        else:
            domain = "general"

        return SkillDefinition(
            skill_id=f"skill_{uuid.uuid4().hex[:10]}",
            name=name,
            description=task,
            steps=steps,
            domain=domain,
            tags=[domain],
        )
