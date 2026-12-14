"""Lazy Skill / Executor registry for ALttP ADR-0010 route policies.

Never imports ``alttp.routes`` at module load time so splice tooling works
even while route skills are developed or absent.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class SkillEntry:
    """One named, lazily imported route skill or executor."""

    skill_id: str
    module: str
    func: str
    description: str
    mode: str = "skill"
    restore_free: bool = True

    def load(self) -> Callable[..., Any]:
        mod = importlib.import_module(self.module)
        fn = getattr(mod, self.func, None)
        if not callable(fn):
            raise AttributeError(
                f"Skill {self.skill_id!r}: {self.module}:{self.func} is not callable"
            )
        return fn

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "module": self.module,
            "func": self.func,
            "description": self.description,
            "mode": self.mode,
            "restore_free": self.restore_free,
        }


# Central registry of ALttP executors (all imported lazily on call).
SKILL_REGISTRY: dict[str, SkillEntry] = {
    "beam.run_leg": SkillEntry(
        skill_id="beam.run_leg",
        module="alttp.routes.skills.beam",
        func="run_beam_leg",
        description="Generic beam-search leg runner (alttp.routes.skills.beam)",
        mode="beam",
        restore_free=False,
    ),
    "tas.follow_segment": SkillEntry(
        skill_id="tas.follow_segment",
        module="alttp.routes.skills.tas_follow",
        func="follow_tas_segment",
        description="Follow a reference TAS segment with reactive alignment",
        mode="tas_follow",
        restore_free=False,
    ),
    "eastern.clear_palace": SkillEntry(
        skill_id="eastern.clear_palace",
        module="alttp.routes.eastern.clear",
        func="play_eastern_palace",
        description="Eastern Palace (0xC9 -> Armos Knights -> Pendant of Courage)",
        mode="skill",
        restore_free=True,
    ),
}


def register_skill(entry: SkillEntry) -> None:
    """Register or replace a named skill in ``SKILL_REGISTRY``."""
    SKILL_REGISTRY[entry.skill_id] = entry


def list_skills() -> list[SkillEntry]:
    """Return all registered skills sorted by ``skill_id``."""
    return [SKILL_REGISTRY[k] for k in sorted(SKILL_REGISTRY)]


def resolve_executor(target: str) -> Callable[..., Any]:
    """Resolve either a registry key or a ``module.path:func_name`` string."""
    if not target or not isinstance(target, str):
        raise ValueError(f"executor target must be a non-empty string, got {target!r}")
    if target in SKILL_REGISTRY:
        return SKILL_REGISTRY[target].load()
    if ":" in target:
        mod_name, func_name = target.split(":", 1)
        if not mod_name or not func_name:
            raise ValueError(f"invalid module:func target {target!r}")
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, func_name, None)
        if not callable(fn):
            raise AttributeError(f"target {target!r} is not callable")
        return fn
    raise KeyError(
        f"unknown skill {target!r}; pass a registered name or 'module.path:func_name'"
    )


__all__ = [
    "SKILL_REGISTRY",
    "SkillEntry",
    "list_skills",
    "register_skill",
    "resolve_executor",
]
