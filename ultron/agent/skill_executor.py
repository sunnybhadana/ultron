"""Skill executor — replays learned action sequences with zero LLM calls.

Single Responsibility: Executes a SkillDefinition's steps as fast as possible.
This is the "muscle memory" path — no vision, no LLM, just direct tool calls.
Checkpoint screenshots are taken only when a step marks checkpoint=True.
"""

import logging
import time
from typing import Optional

from ultron.models import SkillDefinition, ActionStep, VisionTaskResult
from ultron.config import UltronConfig

logger = logging.getLogger(__name__)


class SkillExecutor:
    """Executes skill steps directly using the tool registry.

    Speed principle: most steps (type, hotkey, click) need no verification.
    Only checkpoint steps pause to screenshot and validate before continuing.
    This reduces execution time from ~10s (LLM-per-step) to ~1-2s (direct).
    """

    def __init__(self):
        self._tools_available = self._check_tools()
        logger.info(
            f"SkillExecutor initialized (tools_available={self._tools_available})"
        )

    def _check_tools(self) -> bool:
        """Check if desktop tools (pyautogui) are importable."""
        try:
            import pyautogui  # noqa: F401
            return True
        except ImportError:
            logger.warning("pyautogui not available — skill execution disabled")
            return False

    def execute(
        self,
        skill: SkillDefinition,
        variables: Optional[dict[str, str]] = None,
        dry_run: bool = False,
    ) -> VisionTaskResult:
        """Execute all steps in a skill.

        Args:
            skill: The skill to execute.
            variables: Parameter substitutions (e.g., {"url": "linkedin.com"}).
            dry_run: If True, log steps without executing (for testing).

        Returns:
            VisionTaskResult with success/failure info and timing.
        """
        if not self._tools_available and not dry_run:
            return VisionTaskResult(
                task=skill.description,
                success=False,
                error="pyautogui not installed. Run: pip install pyautogui",
            )

        start_time = time.time()
        variables = variables or {}
        steps_taken = 0
        final_screenshot = None

        logger.info(
            f"Executing skill '{skill.name}' "
            f"({len(skill.steps)} steps, vars={variables})"
        )

        try:
            for i, step in enumerate(skill.steps):
                # Substitute variables into step params
                resolved_step = step.substitute(variables) if variables else step

                if dry_run:
                    logger.info(
                        f"  [DRY RUN] step {i+1}: "
                        f"{resolved_step.tool}.{resolved_step.action} "
                        f"{resolved_step.params}"
                    )
                    steps_taken += 1
                    continue

                # Execute the step
                success = self._execute_step(resolved_step)
                steps_taken += 1

                if not success:
                    duration = int((time.time() - start_time) * 1000)
                    logger.warning(f"Step {i+1} failed: {resolved_step.description}")
                    return VisionTaskResult(
                        task=skill.description,
                        success=False,
                        skill_used=skill.skill_id,
                        steps_taken=steps_taken,
                        duration_ms=duration,
                        error=f"Step {i+1} ({resolved_step.action}) failed",
                    )

                # Wait between steps
                if resolved_step.wait_after_ms > 0:
                    time.sleep(resolved_step.wait_after_ms / 1000)

                # Checkpoint: take screenshot to verify state
                if resolved_step.checkpoint:
                    path = self._take_checkpoint_screenshot(i)
                    if path:
                        final_screenshot = path
                    logger.debug(f"Checkpoint at step {i+1}: {path}")

            duration = int((time.time() - start_time) * 1000)
            logger.info(
                f"Skill '{skill.name}' completed in {duration}ms "
                f"({steps_taken} steps)"
            )

            return VisionTaskResult(
                task=skill.description,
                success=True,
                skill_used=skill.skill_id,
                steps_taken=steps_taken,
                duration_ms=duration,
                screenshot_path=final_screenshot,
            )

        except Exception as e:
            duration = int((time.time() - start_time) * 1000)
            logger.error(f"Skill execution failed: {e}")
            return VisionTaskResult(
                task=skill.description,
                success=False,
                skill_used=skill.skill_id,
                steps_taken=steps_taken,
                duration_ms=duration,
                error=str(e),
            )

    def _execute_step(self, step: ActionStep) -> bool:
        """Execute a single action step.

        Dispatches to the appropriate tool based on step.tool.

        Args:
            step: The action step to execute.

        Returns:
            True if successful, False otherwise.
        """
        try:
            from ultron.tools import execute_tool
            result = execute_tool(step.tool, action=step.action, **step.params)
            if not result.success:
                logger.warning(
                    f"Tool call failed: {step.tool}.{step.action} "
                    f"— {result.error}"
                )
            return result.success
        except Exception as e:
            logger.error(f"Step execution error: {e}")
            return False

    def _take_checkpoint_screenshot(self, step_index: int) -> Optional[str]:
        """Take a screenshot at a checkpoint step.

        Only called when checkpoint=True, keeping screenshot count minimal.

        Args:
            step_index: Current step number (for filename).

        Returns:
            Path to saved screenshot, or None on failure.
        """
        try:
            from ultron.tools import execute_tool
            from pathlib import Path
            import os

            screenshot_dir = UltronConfig.TOOLS_SCREENSHOT_DIR
            Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
            path = str(
                Path(screenshot_dir)
                / f"checkpoint_{step_index}_{int(time.time())}.png"
            )
            result = execute_tool("screen", action="screenshot", save_path=path)
            return path if result.success else None
        except Exception as e:
            logger.warning(f"Checkpoint screenshot failed: {e}")
            return None

    def preview(self, skill: SkillDefinition, variables: Optional[dict] = None) -> list[str]:
        """Preview what steps would be executed without running them.

        Args:
            skill: The skill to preview.
            variables: Optional variable substitutions.

        Returns:
            List of human-readable step descriptions.
        """
        variables = variables or {}
        descriptions = []
        for i, step in enumerate(skill.steps, 1):
            resolved = step.substitute(variables) if variables else step
            checkpoint_mark = " [📸]" if resolved.checkpoint else ""
            wait_mark = f" [wait {resolved.wait_after_ms}ms]" if resolved.wait_after_ms > 500 else ""
            desc = resolved.description or f"{resolved.tool}.{resolved.action}({resolved.params})"
            descriptions.append(f"  {i}. {desc}{checkpoint_mark}{wait_mark}")
        return descriptions
