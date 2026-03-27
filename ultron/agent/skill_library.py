"""Skill library — persistent storage and semantic search for learned skills.

Single Responsibility: Stores, retrieves, and manages SkillDefinitions.
Open/Closed: Storage backend swappable without changing retrieval logic.
Dependency Inversion: Depends on Embedder abstraction, not a specific model.
"""

import json
import logging
import uuid
from pathlib import Path
from typing import Optional

from ultron.models import SkillDefinition, SkillMatch, ActionStep
from ultron.embeddings.base import Embedder
from ultron.embeddings import LocalEmbedder
from ultron.config import UltronConfig

logger = logging.getLogger(__name__)

# Minimum similarity score to consider a skill a match
_MATCH_THRESHOLD = 0.72

# Collection name in the vector store
_SKILLS_COLLECTION = "ultron_skills"

# JSON file for full skill data (vector store holds embeddings + IDs only)
_SKILLS_JSON = Path(UltronConfig.CHROMA_PERSIST_DIR).parent / "skills.json"


class SkillLibrary:
    """Manages the library of learned desktop automation skills.

    Skills are stored in two places:
    - JSON file: full skill data (steps, stats, metadata)
    - Vector store: skill description embeddings for semantic search

    This split lets us do fast semantic matching (vector store) and then
    load the full skill (JSON) when we need to execute it.
    """

    def __init__(self, embedder: Optional[Embedder] = None, vector_store=None):
        self._embedder = embedder or LocalEmbedder()
        self._vector_store = vector_store
        self._skills: dict[str, SkillDefinition] = {}  # in-memory cache

        if self._vector_store is None:
            self._init_vector_store()

        self._load_from_disk()
        logger.info(f"SkillLibrary initialized with {len(self._skills)} skills")

    def _init_vector_store(self):
        """Initialize ChromaDB vector store."""
        try:
            from ultron.vectorstore import ChromaVectorStore
            self._vector_store = ChromaVectorStore(
                persist_dir=UltronConfig.CHROMA_PERSIST_DIR
            )
        except Exception as e:
            logger.warning(f"Vector store unavailable: {e}")
            self._vector_store = None

    def _load_from_disk(self):
        """Load skill definitions from JSON file."""
        if not _SKILLS_JSON.exists():
            return
        try:
            raw = json.loads(_SKILLS_JSON.read_text())
            for skill_data in raw:
                skill = self._deserialize(skill_data)
                self._skills[skill.skill_id] = skill
            logger.debug(f"Loaded {len(self._skills)} skills from disk")
        except Exception as e:
            logger.error(f"Failed to load skills from disk: {e}")

    def _save_to_disk(self):
        """Persist all skills to JSON file."""
        try:
            _SKILLS_JSON.parent.mkdir(parents=True, exist_ok=True)
            data = [self._serialize(s) for s in self._skills.values()]
            _SKILLS_JSON.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.error(f"Failed to save skills to disk: {e}")

    # ── CRUD ──────────────────────────────────────────────────────

    def save_skill(self, skill: SkillDefinition) -> str:
        """Save a skill to the library.

        Stores the full skill in JSON and its description embedding
        in the vector store for fast semantic matching.

        Args:
            skill: The skill to save.

        Returns:
            The skill's ID.
        """
        self._skills[skill.skill_id] = skill
        self._save_to_disk()

        # Store description embedding for semantic search
        if self._vector_store:
            from ultron.models import Document
            doc = Document(
                text=skill.description,
                metadata={
                    "skill_id": skill.skill_id,
                    "name": skill.name,
                    "domain": skill.domain,
                    "tags": ",".join(skill.tags),
                    "parameters": ",".join(skill.parameters),
                    "type": "skill",
                },
            )
            try:
                self._vector_store.add_documents([doc], collection=_SKILLS_COLLECTION)
            except Exception as e:
                logger.warning(f"Failed to index skill in vector store: {e}")

        logger.info(f"Saved skill '{skill.name}' ({skill.skill_id})")
        return skill.skill_id

    def get_skill(self, skill_id: str) -> Optional[SkillDefinition]:
        """Get a skill by ID.

        Args:
            skill_id: The skill's unique ID.

        Returns:
            SkillDefinition or None if not found.
        """
        return self._skills.get(skill_id)

    def delete_skill(self, skill_id: str) -> bool:
        """Delete a skill from the library.

        Args:
            skill_id: The skill to delete.

        Returns:
            True if deleted, False if not found.
        """
        if skill_id not in self._skills:
            return False
        del self._skills[skill_id]
        self._save_to_disk()
        logger.info(f"Deleted skill {skill_id}")
        return True

    def list_skills(self, domain: Optional[str] = None) -> list[SkillDefinition]:
        """List all skills, optionally filtered by domain.

        Args:
            domain: Optional domain filter.

        Returns:
            List of SkillDefinition objects.
        """
        skills = list(self._skills.values())
        if domain:
            skills = [s for s in skills if s.domain == domain]
        return sorted(skills, key=lambda s: s.success_count, reverse=True)

    def update_stats(self, skill_id: str, success: bool, duration_ms: int = 0):
        """Update a skill's performance stats.

        Args:
            skill_id: The skill to update.
            success: Whether the execution succeeded.
            duration_ms: How long execution took.
        """
        skill = self._skills.get(skill_id)
        if not skill:
            return
        if success:
            skill.record_success(duration_ms)
        else:
            skill.record_failure()
        self._save_to_disk()

    # ── Search ─────────────────────────────────────────────────────

    def find_skill(self, task: str, top_k: int = 3) -> Optional[SkillMatch]:
        """Find the best matching skill for a task description.

        Uses semantic search to find the closest skill, then extracts
        any variable parameters from the task description.

        Args:
            task: Natural language task description.
            top_k: Number of candidates to consider.

        Returns:
            Best SkillMatch above threshold, or None.
        """
        if not self._skills:
            return None

        # Try vector store semantic search first
        if self._vector_store:
            try:
                results = self._vector_store.query(
                    query_text=task,
                    collection=_SKILLS_COLLECTION,
                    top_k=top_k,
                )
                for result in results:
                    if result.score >= _MATCH_THRESHOLD:
                        skill_id = result.metadata.get("skill_id")
                        skill = self._skills.get(skill_id)
                        if skill:
                            variables = self._extract_variables(task, skill)
                            logger.info(
                                f"Skill match: '{skill.name}' "
                                f"(score={result.score:.2f}, vars={variables})"
                            )
                            return SkillMatch(
                                skill=skill,
                                score=result.score,
                                variables=variables,
                            )
            except Exception as e:
                logger.warning(f"Vector search failed, falling back to text: {e}")

        # Fallback: simple keyword matching
        return self._keyword_match(task)

    def _keyword_match(self, task: str) -> Optional[SkillMatch]:
        """Fallback keyword-based skill matching.

        Args:
            task: Task description.

        Returns:
            Best keyword match or None.
        """
        task_lower = task.lower()
        best_score = 0.0
        best_skill = None

        for skill in self._skills.values():
            desc_lower = skill.description.lower()
            # Count shared words
            task_words = set(task_lower.split())
            desc_words = set(desc_lower.split())
            shared = task_words & desc_words
            if not shared:
                continue
            score = len(shared) / max(len(task_words), len(desc_words))
            # Also check name keywords
            name_words = set(skill.name.replace("_", " ").lower().split())
            if task_words & name_words:
                score += 0.2
            if score > best_score:
                best_score = score
                best_skill = skill

        if best_skill and best_score >= 0.4:
            variables = self._extract_variables(task, best_skill)
            return SkillMatch(skill=best_skill, score=best_score, variables=variables)
        return None

    def _extract_variables(self, task: str, skill: SkillDefinition) -> dict[str, str]:
        """Extract variable values from a task description.

        For a skill with description "open {url} in chrome" and task
        "open linkedin.com in chrome", returns {"url": "linkedin.com"}.

        Args:
            task: The user's task description.
            skill: The matched skill.

        Returns:
            Dict of variable name → extracted value.
        """
        if not skill.parameters:
            return {}

        variables = {}
        task_words = task.lower().split()
        desc_words = skill.description.lower().split()

        # Find positions of non-placeholder words and infer variable positions
        param_positions = []
        desc_template_words = []
        for i, word in enumerate(desc_words):
            if word.startswith("{") and word.endswith("}"):
                param_name = word[1:-1]
                param_positions.append((i, param_name))
                desc_template_words.append(None)  # placeholder
            else:
                desc_template_words.append(word)

        # Simple extraction: words in task that don't appear in template
        template_set = {w for w in desc_template_words if w}
        candidate_words = [w for w in task_words if w not in template_set]

        for i, (pos, param_name) in enumerate(param_positions):
            if i < len(candidate_words):
                variables[param_name] = candidate_words[i]

        return variables

    # ── Serialization ──────────────────────────────────────────────

    def _serialize(self, skill: SkillDefinition) -> dict:
        """Convert a SkillDefinition to a JSON-serializable dict."""
        return {
            "skill_id": skill.skill_id,
            "name": skill.name,
            "description": skill.description,
            "domain": skill.domain,
            "parameters": skill.parameters,
            "tags": skill.tags,
            "success_count": skill.success_count,
            "failure_count": skill.failure_count,
            "avg_duration_ms": skill.avg_duration_ms,
            "created_at": skill.created_at,
            "last_used_at": skill.last_used_at,
            "steps": [
                {
                    "tool": s.tool,
                    "action": s.action,
                    "params": s.params,
                    "wait_after_ms": s.wait_after_ms,
                    "checkpoint": s.checkpoint,
                    "description": s.description,
                }
                for s in skill.steps
            ],
        }

    def _deserialize(self, data: dict) -> SkillDefinition:
        """Reconstruct a SkillDefinition from a JSON dict."""
        steps = [
            ActionStep(
                tool=s["tool"],
                action=s["action"],
                params=s.get("params", {}),
                wait_after_ms=s.get("wait_after_ms", 200),
                checkpoint=s.get("checkpoint", False),
                description=s.get("description", ""),
            )
            for s in data.get("steps", [])
        ]
        return SkillDefinition(
            skill_id=data["skill_id"],
            name=data["name"],
            description=data["description"],
            domain=data.get("domain", "general"),
            parameters=data.get("parameters", []),
            tags=data.get("tags", []),
            success_count=data.get("success_count", 0),
            failure_count=data.get("failure_count", 0),
            avg_duration_ms=data.get("avg_duration_ms", 0),
            created_at=data.get("created_at", ""),
            last_used_at=data.get("last_used_at"),
            steps=steps,
        )
