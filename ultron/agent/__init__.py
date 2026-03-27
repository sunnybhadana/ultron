"""Vision Agent module — autonomous desktop task execution with skill memory.

Architecture:
    VisionAgent (orchestrator)
        ├── SkillLibrary   — stores/retrieves learned action sequences
        ├── SkillExecutor  — fast skill replay, zero LLM calls
        └── DiscoveryLoop  — LLM vision loop for unknown tasks
"""

from ultron.agent.skill_library import SkillLibrary
from ultron.agent.skill_executor import SkillExecutor
from ultron.agent.discovery_loop import DiscoveryLoop
from ultron.agent.vision_agent import VisionAgent

__all__ = ["SkillLibrary", "SkillExecutor", "DiscoveryLoop", "VisionAgent"]
