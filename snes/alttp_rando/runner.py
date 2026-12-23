"""Unified ALTTP Randomizer runner orchestrating boot, perception, planning, skills, and tapes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from alttp_rando.live import (
    LiveGuardEnv,
    LiveRestoreViolation,
    build_failure_diagnostic,
    summarize_execution_costs,
)
from alttp_rando.tape import (
    RouteTape,
    compute_file_sha256,
    read_env_wram_bytes,
    sanitize_snes_action,
)


@dataclass
class AlttpRandoRunReport:
    """Structured result emitted by :func:`run_seed`."""

    rom_path: str
    rom_sha256: str
    seed_id: str
    mode: str
    live_mode: bool
    pace_realtime: bool
    spoiler_path: str | None
    tape_path: str | None
    steps_requested: int
    steps_executed: int
    steps_succeeded: int
    steps_failed: int
    pass_rate: float
    boot_frames: int
    total_frames: int
    wall_s: float
    stopped_reason: str
    checks_collected: list[str] = field(default_factory=list)
    items_gained: list[str] = field(default_factory=list)
    regions_visited: list[str] = field(default_factory=list)
    pendants_count: int = 0
    crystals_count: int = 0
    ganon_defeated: bool = False
    final_region: str = ""
    final_room_id: int = 0
    final_screen_id: int = 0
    final_hp: int = 0
    max_hp: int = 0
    steps: list[dict[str, Any]] = field(default_factory=list)
    execution_summary: dict[str, Any] = field(default_factory=dict)
    realtime_report: dict[str, Any] | None = None
    banned_edges: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_edge_spec(spec: str) -> str:
    """Normalize an edge specification string for ``--ban-edge``."""
    cleaned = str(spec).strip()
    if not cleaned:
        raise ValueError("Edge specification cannot be empty")
    return cleaned


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".json", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        json.dump(payload, tmp, indent=2)
        tmp.write("\n")
    try:
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_steps_from_path(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            meta_key = "step_meta" if "step_meta" in data else "metadata"
            meta = json.loads(str(data[meta_key].item()))
        ckpt = meta.get("checkpoint") or {}
        return [s for s in (ckpt.get("steps") or ()) if isinstance(s, dict)]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("steps"), list):
        return [s for s in payload["steps"] if isinstance(s, dict)]
    return []


class _LocalExecutionStats:
    """Minimal fallback ExecutionStats used if ``alttp_rando.world.ExecutionStats`` is absent."""

    def __init__(self) -> None:
        self.edges: dict[str, dict[str, Any]] = {}

    def record(self, edge_key: str, *, success: bool, frames: int = 0, hp_loss: int = 0) -> None:
        entry = self.edges.setdefault(
            edge_key, {"attempts": 0, "passes": 0, "frames": [], "hp_losses": []}
        )
        entry["attempts"] += 1
        if success:
            entry["passes"] += 1
        entry["frames"].append(int(frames))
        entry["hp_losses"].append(max(0, int(hp_loss)))

    def to_dict(self) -> dict[str, Any]:
        return {"edges": dict(self.edges)}


def _record_edge_stat(stats: Any, edge_key: str, *, success: bool, frames: int, hp_loss: int) -> None:
    if stats is None or not edge_key:
        return
    rec_step = getattr(stats, "record_step", None)
    if callable(rec_step):
        rec_step(edge_key, ok=success, frames=frames, hp_loss=hp_loss)
        return
    for name in ("record", "record_attempt", "update_edge"):
        fn = getattr(stats, name, None)
        if callable(fn):
            fn(edge_key, success=success, frames=frames, hp_loss=hp_loss)
            return


def pool_execution_stats(
    stats_paths: Sequence[Path | str] | None, *, stats_obj: Any | None = None
) -> Any:
    """Pool edge execution statistics from `.npz` tapes, progress JSONs, or stats JSONs."""
    existing_paths = [Path(p) for p in (stats_paths or ()) if Path(p).is_file()]
    stats = stats_obj
    if stats is None:
        try:
            from alttp_rando.world import ExecutionStats

            if existing_paths:
                return ExecutionStats.from_files(existing_paths)
            return ExecutionStats()
        except Exception:
            stats = _LocalExecutionStats()

    for path in existing_paths:
        if hasattr(stats, "merge") and hasattr(type(stats), "load"):
            try:
                stats.merge(type(stats).load(path))
                continue
            except Exception:
                pass
        for step in _load_steps_from_path(path):
            edge_key = str(
                step.get("edge_key")
                or f"{step.get('from_region', '')}->{step.get('to_region', '')}"
            )
            hp_b, hp_a = step.get("hp_before"), step.get("hp_after")
            hp_loss = max(0, int(hp_b) - int(hp_a)) if (hp_b is not None and hp_a is not None) else 0
            _record_edge_stat(
                stats,
                edge_key,
                success=bool(step.get("success", False)),
                frames=int(step.get("frames", 0) or 0),
                hp_loss=hp_loss,
            )
    return stats


def _apply_banned_edges(world: Any, banned_edges: Sequence[str]) -> None:
    if not banned_edges or world is None:
        return
    ban_fn = getattr(world, "ban_edge", None)
    for edge in banned_edges:
        if callable(ban_fn):
            ban_fn(edge)
        elif hasattr(world, "banned_edges") and isinstance(world.banned_edges, set):
            world.banned_edges.add(edge)


def _world_to_dict(world: Any) -> dict[str, Any]:
    fn = getattr(world, "to_dict", None) if world is not None else None
    raw = fn() if callable(fn) else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def _restore_world_from_dict(world: Any, data: Mapping[str, Any]) -> Any:
    if not data:
        return world
    from_dict = getattr(type(world), "from_dict", None)
    if callable(from_dict):
        try:
            return from_dict(data)
        except Exception:
            pass
    load_fn = getattr(world, "load_dict", None)
    if callable(load_fn):
        try:
            load_fn(data)
        except Exception:
            pass
    return world


def _update_world_from_perception(world: Any, perception: Any) -> None:
    if world is None or perception is None:
        return
    for name in ("observe_perception", "observe", "update_from_perception"):
        fn = getattr(world, name, None)
        if callable(fn):
            fn(perception)
            return
    region = str(getattr(perception, "current_region", "") or "")
    if region and isinstance(getattr(world, "visited_regions", None), set):
        world.visited_regions.add(region)
    if isinstance(getattr(world, "collected_checks", None), set):
        world.collected_checks.update(getattr(perception, "collected_checks", ()))


def _record_world_step_outcome(
    world: Any,
    step: Any,
    edge_key: str,
    *,
    success: bool,
    checks_gained: Sequence[str],
    items_gained: Sequence[str],
    max_retries: int,
) -> None:
    if world is None:
        return
    obs_res = getattr(world, "observe_step_result", None)
    if callable(obs_res):
        obs_res(step, success, checks_gained=checks_gained, items_gained=items_gained)
        return
    if not edge_key:
        return
    if not success:
        failed_counts = getattr(world, "failed_edges", None)
        if isinstance(failed_counts, dict):
            failed_counts[edge_key] = int(failed_counts.get(edge_key, 0)) + 1
            if failed_counts[edge_key] >= max_retries:
                _apply_banned_edges(world, (edge_key,))


def _extract_pendants_crystals_ganon(perception: Any) -> tuple[int, int, bool]:
    inv = getattr(perception, "inventory", None)
    pendants = crystals = 0
    if inv is not None:
        raw_p = getattr(inv, "pendants", 0)
        pendants = int(raw_p).bit_count() if isinstance(raw_p, int) else len(raw_p or ())
        raw_c = getattr(inv, "crystals", 0)
        crystals = int(raw_c).bit_count() if isinstance(raw_c, int) else len(raw_c or ())
    return pendants, crystals, int(getattr(perception, "game_mode", 0)) in (0x19, 0x1A)


def _reachable_checks_for_audit(logic: Any, perception: Any) -> list[str]:
    fn = getattr(logic, "uncollected_reachable_checks", None) if logic is not None else None
    if not callable(fn) or perception is None:
        return []
    try:
        res = fn(perception)
    except Exception:
        return []
    cur_region = str(getattr(perception, "current_region", "") or "")
    region_loc_names: set[str] | None = None
    in_region_fn = getattr(logic, "locations_in_region", None)
    if cur_region and callable(in_region_fn):
        try:
            region_loc_names = {str(getattr(loc, "name", loc)) for loc in in_region_fn(cur_region)}
        except Exception:
            region_loc_names = None
    out: list[str] = []
    for item in res or ():
        name = item if isinstance(item, str) else (getattr(item, "name", None) or getattr(item, "location", None))
        if not name:
            continue
        name_s = str(name)
        if region_loc_names is not None and name_s not in region_loc_names:
            continue
        reg = None if isinstance(item, str) else getattr(item, "region", None)
        if cur_region and reg and str(reg) != cur_region:
            continue
        out.append(name_s)
    return out


def _default_env_factory(rom_path: Path, *, render: bool = False) -> Any:
    from alttp_rando.env import make_rando_env
    return make_rando_env(rom_path, render=render, skip_dsp=True)


def _default_boot_fn(env: Any, *, mode: str = "open", max_frames: int = 3600) -> Any:
    from alttp_rando.boot import boot_alttpr_poweron
    return boot_alttpr_poweron(env, mode=mode, max_frames=max_frames)


def _default_read_perception(wram: bytes, *, frame: int = 0) -> Any:
    from alttp_rando.state import read_perception
    return read_perception(wram, frame=frame)


def _default_logic_factory() -> Any:
    from alttp_rando.logic import AlttpLogicIndex
    return AlttpLogicIndex()


def _default_world_factory() -> Any:
    from alttp_rando.world import BlindWorldGraph
    return BlindWorldGraph()


def _default_planner_fn(perception: Any, world: Any, logic: Any, stats: Any) -> Any:
    from alttp_rando.world import choose_next_goal
    return choose_next_goal(perception, world, logic, stats)


def _default_spoiler_guide_factory(spoiler_path: Path) -> Any:
    from alttp_rando.spoiler_guide import SpoilerGuide
    return SpoilerGuide(spoiler_path)


def _default_session_factory(
    env: Any, *, rom_bytes: bytes | None = None, on_step: Callable[[np.ndarray], None] | None = None
) -> Any:
    from alttp_rando.skills import RandoSession
    return RandoSession(env, rom_bytes=rom_bytes, on_step=on_step)


def _default_execute_step(session: Any, step: Any, perception: Any) -> Any:
    from alttp_rando.skills import execute_goal_step
    return execute_goal_step(session, step, perception)


def _save_tape_boundary(
    tape: RouteTape, env: Any, ckpt: dict[str, Any], events: Sequence[str], live_guard: LiveGuardEnv | None
) -> None:
    if live_guard is not None:
        with live_guard.suspend_timing():
            tape.save(env, ckpt, events=events, save_fork_checkpoint=True)
    else:
        tape.save(env, ckpt, events=events, save_fork_checkpoint=True)


def run_seed(
    rom_path: Path | str,
    *,
    max_steps: int = 10,
    tape_path: Path | str | None = None,
    resume: bool = False,
    start_state_path: Path | str | None = None,
    live_mode: bool = False,
    pace_realtime: bool = False,
    spoiler_path: Path | str | None = None,
    banned_edges: Sequence[str] | None = None,
    stats_paths: Sequence[Path | str] | None = None,
    progress_file: Path | str | None = None,
    save_graph_path: Path | str | None = None,
    mode: str = "open",
    seed_id: str = "",
    max_seconds: float = 0.0,
    max_retries: int = 2,
    low_hp_threshold: int = 16,
    boot_max_frames: int = 3600,
    log: Callable[[str], None] | None = None,
    env_factory: Callable[[Path], Any] | None = None,
    boot_fn: Callable[..., Any] | None = None,
    read_perception_fn: Callable[..., Any] | None = None,
    logic_factory: Callable[[], Any] | None = None,
    world_factory: Callable[[], Any] | None = None,
    planner_fn: Callable[..., Any] | None = None,
    spoiler_guide_factory: Callable[[Path], Any] | None = None,
    session_factory: Callable[..., Any] | None = None,
    execute_step_fn: Callable[..., Any] | None = None,
) -> AlttpRandoRunReport:
    """Run the ALTTP Randomizer solver loop on a single seed ROM."""
    del low_hp_threshold
    rom = Path(rom_path)
    if start_state_path is not None and (tape_path is not None or resume):
        raise ValueError("Tape modes (--record/--resume) require power-on; remove --state.")
    if start_state_path is not None and live_mode:
        raise ValueError("--live mode requires power-on; remove --state.")

    rom_bytes = rom.read_bytes()
    rom_sha256 = compute_file_sha256(rom)
    resolved_seed_id = seed_id or (
        rom.parent.name if rom.parent.name.startswith("seed_") else rom.stem
    )
    resolved_spoiler = Path(spoiler_path) if spoiler_path is not None else None
    resolved_tape_path = Path(tape_path) if tape_path is not None else None
    resolved_progress = Path(progress_file) if progress_file is not None else None

    make_env = env_factory or _default_env_factory
    do_boot = boot_fn or _default_boot_fn
    read_perc = read_perception_fn or _default_read_perception
    make_logic = logic_factory or _default_logic_factory
    make_world = world_factory or _default_world_factory
    do_plan = planner_fn or _default_planner_fn
    make_guide = spoiler_guide_factory or _default_spoiler_guide_factory
    make_session = session_factory or _default_session_factory
    exec_step = execute_step_fn or _default_execute_step

    parsed_bans = [parse_edge_spec(e) for e in (banned_edges or ())]
    t_run_start = time.monotonic()
    deadline = (t_run_start + max_seconds) if max_seconds > 0.0 else None

    raw_env = make_env(rom)
    live_guard = LiveGuardEnv(raw_env, pace_realtime=pace_realtime) if live_mode else None
    env: Any = live_guard if live_guard is not None else raw_env

    tape: RouteTape | None = None
    steps_log: list[dict[str, Any]] = []
    checks_collected: list[str] = []
    checks_set: set[str] = set()
    items_gained: list[str] = []
    regions_visited: list[str] = []
    regions_set: set[str] = set()
    boot_frames = total_frames = 0
    stopped_reason = "max_steps_reached"
    error_msg = ""

    def _build_checkpoint(world_obj: Any, perception_obj: Any) -> dict[str, Any]:
        return {
            "world": _world_to_dict(world_obj),
            "location": {
                "region": str(getattr(perception_obj, "current_region", "")),
                "room_id": int(getattr(perception_obj, "room_id", 0)),
                "screen_id": int(getattr(perception_obj, "screen_id", 0)),
                "hp": int(getattr(perception_obj, "hp", 0)),
                "max_hp": int(getattr(perception_obj, "max_hp", 0)),
            },
            "steps": list(steps_log),
            "total_frames": int(total_frames),
            "checks": list(checks_collected),
            "items": list(items_gained),
        }

    def _build_report(perception_obj: Any | None, world_obj: Any | None) -> AlttpRandoRunReport:
        executed = len(steps_log)
        succeeded = sum(1 for s in steps_log if s.get("success"))
        pendants_c, crystals_c, ganon_ok = (
            _extract_pendants_crystals_ganon(perception_obj) if perception_obj else (0, 0, False)
        )
        return AlttpRandoRunReport(
            rom_path=str(rom),
            rom_sha256=rom_sha256,
            seed_id=resolved_seed_id,
            mode=mode,
            live_mode=live_mode,
            pace_realtime=pace_realtime,
            spoiler_path=str(resolved_spoiler) if resolved_spoiler is not None else None,
            tape_path=str(resolved_tape_path) if resolved_tape_path is not None else None,
            steps_requested=int(max_steps),
            steps_executed=executed,
            steps_succeeded=succeeded,
            steps_failed=executed - succeeded,
            pass_rate=round(succeeded / executed, 4) if executed > 0 else 0.0,
            boot_frames=int(boot_frames),
            total_frames=int(total_frames),
            wall_s=round(time.monotonic() - t_run_start, 3),
            stopped_reason=stopped_reason,
            checks_collected=list(checks_collected),
            items_gained=list(items_gained),
            regions_visited=list(regions_visited),
            pendants_count=pendants_c,
            crystals_count=crystals_c,
            ganon_defeated=ganon_ok,
            final_region=str(getattr(perception_obj, "current_region", "")) if perception_obj else "",
            final_room_id=int(getattr(perception_obj, "room_id", 0)) if perception_obj else 0,
            final_screen_id=int(getattr(perception_obj, "screen_id", 0)) if perception_obj else 0,
            final_hp=int(getattr(perception_obj, "hp", 0)) if perception_obj else 0,
            max_hp=int(getattr(perception_obj, "max_hp", 0)) if perception_obj else 0,
            steps=list(steps_log),
            execution_summary=summarize_execution_costs(steps_log, live_mode=live_mode),
            realtime_report=live_guard.realtime_report() if live_guard is not None else None,
            banned_edges=list(parsed_bans),
            error=error_msg,
        )

    def _flush_progress(perception_obj: Any | None, world_obj: Any | None) -> None:
        if resolved_progress is None:
            return
        payload = _build_report(perception_obj, world_obj).to_dict()
        payload["world"] = _world_to_dict(world_obj)
        _atomic_write_json(resolved_progress, payload)

    perception: Any = None
    world: Any = None
    try:
        logic = make_logic()
        world = make_world()
        stats = pool_execution_stats(stats_paths)
        guide = make_guide(resolved_spoiler) if resolved_spoiler is not None else None

        if resume and resolved_tape_path is not None:
            tape = RouteTape(resolved_tape_path, rom, seed_id=resolved_seed_id, mode=mode)
            tape.load(verify_rom=True)
            if live_guard is not None:
                with live_guard.suspend_timing():
                    tape.replay(env)
            else:
                tape.replay(env)
            boot_frames, total_frames = tape.boot_frames, len(tape.frames)
            ckpt = tape.checkpoint
            steps_log = [dict(s) for s in ckpt.get("steps", ())]
            for chk in ckpt.get("checks", ()):
                if str(chk) not in checks_set:
                    checks_set.add(str(chk))
                    checks_collected.append(str(chk))
            items_gained = [str(it) for it in ckpt.get("items", ())]
            world = _restore_world_from_dict(world, ckpt.get("world", {}))
            if log is not None:
                log(f"[alttp_rando] resumed {resolved_tape_path} ({len(steps_log)} steps, {total_frames}f)")
        elif start_state_path is not None:
            em = getattr(env, "em", env)
            set_state = getattr(em, "set_state", None) or getattr(env, "set_state", None)
            if not callable(set_state):
                raise AttributeError("Environment does not support set_state()")
            env.reset()
            set_state(Path(start_state_path).read_bytes())
        else:
            boot_res = do_boot(env, mode=mode, max_frames=boot_max_frames)
            if not getattr(boot_res, "ok", False):
                stopped_reason = "boot_failed"
                error_msg = str(getattr(boot_res, "error", "power-on boot failed"))
                return _build_report(None, world)
            boot_frames = total_frames = int(getattr(boot_res, "frames", 0))
            if resolved_tape_path is not None:
                tape = RouteTape(
                    resolved_tape_path, rom, seed_id=resolved_seed_id, boot_frames=boot_frames, mode=mode
                )
                boot_actions = getattr(boot_res, "actions", None)
                if boot_actions is not None:
                    tape.extend(boot_actions)

        if hasattr(world, "max_retries"):
            world.max_retries = int(max_retries)
        _apply_banned_edges(world, parsed_bans)

        perception = read_perc(read_env_wram_bytes(env), frame=total_frames)
        _update_world_from_perception(world, perception)
        init_region = str(getattr(perception, "current_region", "") or "")
        if init_region and init_region not in regions_set:
            regions_set.add(init_region)
            regions_visited.append(init_region)
        for chk in sorted(getattr(perception, "collected_checks", ())):
            if str(chk) not in checks_set:
                checks_set.add(str(chk))
                checks_collected.append(str(chk))

        if tape is not None and not resume:
            _save_tape_boundary(tape, env, _build_checkpoint(world, perception), ["power_on_boot"], live_guard)
        _flush_progress(perception, world)

        while len(steps_log) < max_steps:
            if deadline is not None and time.monotonic() >= deadline:
                stopped_reason = "time_budget_reached"
                break
            if _extract_pendants_crystals_ganon(perception)[2]:
                stopped_reason = "victory"
                break

            plan = (
                guide.choose_next_goal(perception, world, logic, stats)
                if guide is not None
                else do_plan(perception, world, logic, stats)
            )
            plan_steps = tuple(getattr(plan, "steps", ()) or ())
            if not plan_steps:
                stopped_reason = str(getattr(plan, "reason", "") or "no_reachable_goals")
                break

            for step in plan_steps:
                if len(steps_log) >= max_steps:
                    stopped_reason = "max_steps_reached"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    stopped_reason = "time_budget_reached"
                    break

                step_index = len(steps_log) + 1
                step_id = str(getattr(step, "step_id", f"step_{step_index}"))
                kind = str(getattr(step, "kind", ""))
                target_loc = getattr(step, "target_location", None)
                from_reg = str(getattr(step, "from_region", "") or getattr(perception, "current_region", ""))
                to_reg = str(getattr(step, "to_region", "") or from_reg)
                edge_key = str(getattr(step, "edge_key", "") or f"{from_reg}->{to_reg}")
                expected_item = getattr(step, "expected_item", None)
                hp_before = int(getattr(perception, "hp", 0))
                max_hp_before = int(getattr(perception, "max_hp", 0))
                reachable_before = _reachable_checks_for_audit(logic, perception)
                prev_checks = set(getattr(perception, "collected_checks", ()))

                step_frames_recorded = 0

                def _on_action(action: np.ndarray) -> None:
                    nonlocal step_frames_recorded
                    step_frames_recorded += 1
                    if tape is not None:
                        tape.append(sanitize_snes_action(action))

                session = make_session(env, rom_bytes=rom_bytes, on_step=_on_action)
                if live_guard is not None:
                    live_guard.begin_step_metrics()

                t_step0 = time.monotonic()
                step_ok, step_frames, hp_after = False, 0, hp_before
                gained_checks_t: tuple[str, ...] = ()
                gained_items_t: tuple[str, ...] = ()
                detail, end_region = "", from_reg
                try:
                    res = exec_step(session, step, perception)
                    step_ok = bool(getattr(res, "ok", False))
                    step_frames = max(int(getattr(res, "frames", 0)), step_frames_recorded)
                    hp_after = int(getattr(res, "hp_end", hp_before))
                    gained_checks_t = tuple(str(c) for c in (getattr(res, "checks_gained", ()) or ()))
                    gained_items_t = tuple(str(i) for i in (getattr(res, "items_gained", ()) or ()))
                    detail = str(getattr(res, "reason", "") or "")
                    end_region = str(getattr(res, "end_region", "") or to_reg)
                except LiveRestoreViolation as exc:
                    step_frames, detail = step_frames_recorded, f"live_restore_violation:{exc}"
                except Exception as exc:
                    step_frames, detail = step_frames_recorded, f"exception:{type(exc).__name__}:{exc}"

                step_wall_s = time.monotonic() - t_step0
                total_frames += step_frames

                perception = read_perc(read_env_wram_bytes(env), frame=total_frames)
                _update_world_from_perception(world, perception)
                hp_after = int(getattr(perception, "hp", hp_after))
                post_region = str(getattr(perception, "current_region", "") or end_region)
                if post_region and post_region not in regions_set:
                    regions_set.add(post_region)
                    regions_visited.append(post_region)

                post_checks = set(getattr(perception, "collected_checks", ()))
                merged_checks = list(dict.fromkeys([*gained_checks_t, *sorted(post_checks - prev_checks)]))
                for chk in merged_checks:
                    if chk not in checks_set:
                        checks_set.add(chk)
                        checks_collected.append(chk)
                items_gained.extend(gained_items_t)

                _record_edge_stat(
                    stats, edge_key, success=step_ok, frames=step_frames, hp_loss=max(0, hp_before - hp_after)
                )
                _record_world_step_outcome(
                    world,
                    step,
                    edge_key,
                    success=step_ok,
                    checks_gained=merged_checks,
                    items_gained=gained_items_t,
                    max_retries=max_retries,
                )

                step_rec: dict[str, Any] = {
                    "step_index": step_index,
                    "step_id": step_id,
                    "kind": kind,
                    "target_location": target_loc,
                    "from_region": from_reg,
                    "to_region": to_reg,
                    "end_region": post_region,
                    "edge_key": edge_key,
                    "screen_id": getattr(step, "screen_id", None),
                    "room_id": getattr(step, "room_id", None),
                    "expected_item": expected_item,
                    "success": step_ok,
                    "frames": step_frames,
                    "hp_before": hp_before,
                    "hp_after": hp_after,
                    "checks_gained": merged_checks,
                    "items_gained": list(gained_items_t),
                    "reachable_checks": reachable_before,
                    "detail": detail,
                    "wall_s": round(step_wall_s, 4),
                    "controller_wall_s": round(step_wall_s, 4),
                    "search_wall_s": 0.0,
                    "simulated_frames": 0,
                    "state_restores": 0,
                    "committed_frames": live_guard.step_committed_frames if live_guard else step_frames,
                    "max_frame_stall_ms": round(live_guard.step_max_frame_stall_ms, 3) if live_guard else 0.0,
                    "dropped_realtime_frames": live_guard.step_dropped_realtime_frames if live_guard else 0,
                }
                if not step_ok:
                    step_rec["failure_diagnostic"] = build_failure_diagnostic(
                        step_id=step_id, kind=kind, target_location=target_loc,
                        from_region=from_reg, to_region=to_reg, edge_key=edge_key,
                        hp=hp_after, max_hp=max_hp_before, detail=detail,
                        seed_id=resolved_seed_id, frame=total_frames,
                        tape_boundary=len(tape.boundaries) if tape is not None else None,
                    ).to_dict()
                steps_log.append(step_rec)

                if log is not None:
                    tag = "OK" if step_ok else f"FAIL({detail})"
                    log(
                        f"[alttp_rando] step {step_index}/{max_steps} {kind} "
                        f"{target_loc or edge_key}: {tag} frames={step_frames} "
                        f"hp={hp_before}->{hp_after} checks+={len(merged_checks)}"
                    )

                if tape is not None:
                    events = [f"step:{step_index}:{kind}:{'ok' if step_ok else 'fail'}"]
                    events.extend(f"check:{c}" for c in merged_checks)
                    _save_tape_boundary(tape, env, _build_checkpoint(world, perception), events, live_guard)
                _flush_progress(perception, world)

                if not step_ok:
                    break

        if save_graph_path is not None:
            _atomic_write_json(Path(save_graph_path), _world_to_dict(world))
        return _build_report(perception, world)
    finally:
        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            close_fn()


def replay_tape(
    rom_path: Path | str,
    tape_path: Path | str,
    *,
    headed: bool = False,
    repro_step: int | None = None,
    repro_out: Path | str | None = None,
    spoiler_path: Path | str | None = None,
    env_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Replay a banked tape from power-on, optionally headed or dumping a step repro."""
    rom, tpath = Path(rom_path), Path(tape_path)
    tape = RouteTape(tpath, rom)
    tape.load(verify_rom=True)
    env = env_factory(rom) if env_factory is not None else _default_env_factory(rom, render=headed)
    viewer = None
    try:
        if repro_step is not None:
            out_dir = Path(repro_out) if repro_out is not None else tpath.parent
            return tape.extract_step_repro(
                env, repro_step, out_dir, rom_path=rom,
                spoiler_path=Path(spoiler_path) if spoiler_path is not None else None,
            )
        if headed:
            from retro_harness.headed import attach_headed
            if hasattr(env, "enable_video"):
                env.enable_video()
            viewer = attach_headed(env, title="ALTTP Rando replay", scale=2, speed=2.0)
        tape.replay(env)
        return {
            "ok": True, "tape": str(tpath), "frames": len(tape.frames),
            "boundaries": len(tape.boundaries), "seed_id": tape.seed_id,
            "rom_sha256": tape.rom_sha256, "tape_sha256": tape.tape_sha256,
        }
    finally:
        if viewer is not None:
            viewer.quit()
        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            close_fn()


def fork_tape(
    rom_path: Path | str,
    source_tape_path: Path | str,
    fork_step: int,
    *,
    fork_out: Path | str | None = None,
) -> RouteTape:
    """Fork ``source_tape_path`` at ``fork_step`` completed steps into a new `.npz` tape."""
    src = Path(source_tape_path)
    tape = RouteTape(src, Path(rom_path))
    tape.load(verify_rom=True)
    boundary_idx = tape.find_boundary_for_step(fork_step)
    dest = Path(fork_out) if fork_out is not None else src.with_name(f"{src.stem}_fork_s{fork_step}.npz")
    return tape.fork(dest, boundary_index=boundary_idx)


__all__ = [
    "AlttpRandoRunReport",
    "fork_tape",
    "parse_edge_spec",
    "pool_execution_stats",
    "replay_tape",
    "run_seed",
]
