"""Vision Agent — orchestrates skill lookup, execution, and discovery.

Single Responsibility: Decides whether to replay a skill or run discovery.
Open/Closed: New execution strategies can be added without modifying this class.
Dependency Inversion: Depends on SkillLibrary, SkillExecutor, DiscoveryLoop abstractions.

Speed model:
    Known task  → SkillExecutor (0 LLM calls, ~1-2s)
    Unknown task → DiscoveryLoop (LLM vision at checkpoints only, ~10-30s)
    After discovery → skill saved → next run is instant
"""

import logging
from typing import Optional

from ultron.models import VisionTaskResult, SkillDefinition
from ultron.agent.skill_library import SkillLibrary
from ultron.agent.skill_executor import SkillExecutor
from ultron.agent.discovery_loop import DiscoveryLoop
from ultron.llm import get_llm_provider
from ultron.llm.base import LLMProvider

logger = logging.getLogger(__name__)

# Minimum reliability score to trust a skill for direct execution
_MIN_RELIABILITY_FOR_DIRECT = 0.6


class VisionAgent:
    """Autonomous desktop agent with skill memory.

    Workflow for every task:
    1. Search skill library for a match (semantic similarity)
    2a. Match found + reliable → execute directly, zero LLM calls
    2b. Match found + unreliable → try execution, fall back to discovery on failure
    3.  No match → run discovery loop (LLM vision at checkpoints only)
    4.  After successful discovery → save as skill → future runs are instant
    """

    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        skill_library: Optional[SkillLibrary] = None,
    ):
        self._llm = llm or get_llm_provider()
        self._library = skill_library or SkillLibrary()
        self._executor = SkillExecutor()
        self._discovery = DiscoveryLoop(self._llm)
        logger.info("VisionAgent initialized")

    # ── Main Entry Point ───────────────────────────────────────────

    def run(
        self,
        task: str,
        force_discover: bool = False,
        dry_run: bool = False,
    ) -> VisionTaskResult:
        """Run a task — replay skill if known, discover if not.

        Args:
            task: Natural language task description.
            force_discover: Skip skill lookup and always run discovery.
            dry_run: Preview steps without executing.

        Returns:
            VisionTaskResult with outcome, timing, and skill info.
        """
        logger.info(f"VisionAgent.run: '{task}'")

        # ── Try skill library first ────────────────────────────────
        if not force_discover:
            match = self._library.find_skill(task)
            if match:
                logger.info(
                    f"Skill matched: '{match.skill.name}' "
                    f"(score={match.score:.2f}, reliability={match.skill.reliability:.2f})"
                )
                result = self._executor.execute(
                    match.skill,
                    variables=match.variables,
                    dry_run=dry_run,
                )
                self._library.update_stats(
                    match.skill.skill_id,
                    success=result.success,
                    duration_ms=result.duration_ms,
                )
                if result.success:
                    return result

                # Execution failed — fall through to discovery
                logger.warning(
                    f"Skill '{match.skill.name}' failed, "
                    "falling back to discovery"
                )

        # ── Discovery loop (unknown task or failed skill) ──────────
        if dry_run:
            return VisionTaskResult(
                task=task,
                success=False,
                error="No skill found. Discovery loop would run (skipped in dry_run).",
            )

        logger.info("Running discovery loop...")
        result, new_skill = self._discovery.run(task)

        # Save newly discovered skill
        if result.success and new_skill:
            skill_id = self._library.save_skill(new_skill)
            new_skill.record_success(result.duration_ms)
            self._library.update_stats(skill_id, success=True, duration_ms=result.duration_ms)
            logger.info(
                f"New skill saved: '{new_skill.name}' ({skill_id}) — "
                "future runs will be instant"
            )

        return result

    # ── Skill Management ───────────────────────────────────────────

    def preview(self, task: str) -> list[str]:
        """Preview what steps would run for a task (without executing).

        Args:
            task: Natural language task description.

        Returns:
            List of step descriptions, or message if no skill found.
        """
        match = self._library.find_skill(task)
        if not match:
            return [
                "No skill found for this task.",
                "Run it once with 'ultron agent run' to discover and save the steps.",
            ]
        return self._executor.preview(match.skill, variables=match.variables)

    def teach(
        self,
        name: str,
        description: str,
        steps: list[dict],
        domain: str = "general",
        parameters: Optional[list[str]] = None,
    ) -> str:
        """Manually teach a skill by providing steps directly.

        This bypasses discovery — useful for defining simple skills
        that don't need LLM vision to figure out.

        Args:
            name: Skill name (e.g., "open_linkedin").
            description: Natural language trigger (e.g., "open linkedin in chrome").
            steps: List of step dicts with tool/action/params/wait_after_ms.
            domain: Skill domain.
            parameters: List of {placeholder} names used in steps.

        Returns:
            The new skill's ID.

        Example:
            agent.teach(
                name="open_spotlight",
                description="open spotlight search",
                steps=[
                    {"tool": "keyboard", "action": "hotkey",
                     "params": {"keys": "cmd+space"},
                     "wait_after_ms": 800, "checkpoint": True,
                     "description": "Open Spotlight"},
                ]
            )
        """
        from ultron.models import ActionStep
        import uuid

        action_steps = [
            ActionStep(
                tool=s["tool"],
                action=s["action"],
                params=s.get("params", {}),
                wait_after_ms=s.get("wait_after_ms", 200),
                checkpoint=s.get("checkpoint", False),
                description=s.get("description", ""),
            )
            for s in steps
        ]

        skill = SkillDefinition(
            skill_id=f"skill_{uuid.uuid4().hex[:10]}",
            name=name,
            description=description,
            steps=action_steps,
            domain=domain,
            parameters=parameters or [],
        )
        return self._library.save_skill(skill)

    @property
    def library(self) -> SkillLibrary:
        """Access the underlying skill library."""
        return self._library
