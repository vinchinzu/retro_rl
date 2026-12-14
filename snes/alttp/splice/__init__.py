"""ALttP ADR-0010 Splice Compiler, Route Policy, and NMG Benchmark package."""

from __future__ import annotations

from alttp.splice.assemble import (
    USA_ROM_SHA1,
    endpoint_digest,
    guard_clean_replay,
    load_actions_array,
    prepare_power_on_env,
    read_ram_summary,
    replay_tape_chain,
    tape_sha256,
)
from alttp.splice.benchmark import (
    NMG_SPLITS,
    format_benchmark_report,
    format_rta,
    scan_master_splits,
)
from alttp.splice.registry import (
    SKILL_REGISTRY,
    SkillEntry,
    list_skills,
    register_skill,
    resolve_executor,
)
from alttp.splice.route_policy import (
    LegRule,
    RoutePolicy,
    ab_test_leg,
    build_policy_chain,
    check_leg_expect,
    load_policy,
)

__all__ = [
    "NMG_SPLITS",
    "SKILL_REGISTRY",
    "USA_ROM_SHA1",
    "LegRule",
    "RoutePolicy",
    "SkillEntry",
    "ab_test_leg",
    "build_policy_chain",
    "check_leg_expect",
    "endpoint_digest",
    "format_benchmark_report",
    "format_rta",
    "guard_clean_replay",
    "list_skills",
    "load_actions_array",
    "load_policy",
    "prepare_power_on_env",
    "read_ram_summary",
    "register_skill",
    "replay_tape_chain",
    "resolve_executor",
    "scan_master_splits",
    "tape_sha256",
]
