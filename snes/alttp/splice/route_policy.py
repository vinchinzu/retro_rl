"""ADR-0010 Route Policy compiler, checkpoint seeding, and local leg A/B.

Composes ALttP Clean runs from swappable ``LegRule`` entries across five modes:
  - ``prefix``     — verified power-on or prefix button tape slice
  - ``override``   — searched / curated button tape slice
  - ``skill``      — live RAM-driven controller (registry key or ``module:func``)
  - ``beam``       — beam-search leg runner (``alttp.routes.skills.beam``)
  - ``tas_follow`` — reactive TAS segment follower

Never imports ``alttp.routes`` at module load time; executors are loaded lazily.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.splice.assemble import (
    FPS,
    SNES_BUTTONS,
    USA_ROM_SHA1,
    endpoint_digest,
    load_actions_array,
    normalize_actions,
    prepare_power_on_env,
    read_ram_summary,
    replay_tape_chain,
    tape_sha256,
    verify_rom_sha1,
)
from alttp.splice.benchmark import format_rta, save_checkpoint
from alttp.splice.registry import list_skills, resolve_executor

PROFILES_DIR = GAME_DIR / "policies" / "route_profiles"
VALID_MODES = frozenset({"prefix", "skill", "beam", "tas_follow", "override"})


def _parse_int(value: Any) -> int:
    if isinstance(value, str):
        return int(value, 0)
    return int(value)


@dataclass(frozen=True)
class LegRule:
    """One route leg inside a ``RoutePolicy``."""

    leg_id: str
    name: str
    mode: str
    target: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    from_location: str = ""
    to_location: str = ""
    expect: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"leg {self.leg_id!r}: mode {self.mode!r} not in {sorted(VALID_MODES)}"
            )
        if not self.leg_id:
            raise ValueError("leg_id must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "leg_id": self.leg_id,
            "name": self.name,
            "mode": self.mode,
            "target": self.target,
            "enabled": self.enabled,
            "params": dict(self.params),
            "from_location": self.from_location,
            "to_location": self.to_location,
            "expect": dict(self.expect),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LegRule:
        return cls(
            leg_id=str(data["leg_id"]),
            name=str(data.get("name", data["leg_id"])),
            mode=str(data["mode"]),
            target=str(data["target"]),
            enabled=bool(data.get("enabled", True)),
            params=dict(data.get("params") or {}),
            from_location=str(data.get("from_location", "")),
            to_location=str(data.get("to_location", "")),
            expect=dict(data.get("expect") or {}),
        )


@dataclass(frozen=True)
class RoutePolicy:
    """Ordered list of swappable legs compiling to one ALttP Clean master tape."""

    route_id: str
    name: str
    description: str = ""
    source_prefix: str | None = None
    legs: list[LegRule] = field(default_factory=list)

    def enabled_legs(self, *, stop_after: str | None = None) -> list[LegRule]:
        out: list[LegRule] = []
        found_stop = stop_after is None
        for leg in self.legs:
            if not leg.enabled:
                continue
            out.append(leg)
            if stop_after is not None and leg.leg_id == stop_after:
                found_stop = True
                break
        if stop_after is not None and not found_stop:
            raise KeyError(f"stop_after leg {stop_after!r} not found in enabled legs")
        return out

    def leg_by_id(self, leg_id: str) -> LegRule:
        for leg in self.legs:
            if leg.leg_id == leg_id:
                return leg
        raise KeyError(f"leg {leg_id!r} not found in policy {self.route_id!r}")

    def with_toggles(
        self,
        *,
        enable: Sequence[str] = (),
        disable: Sequence[str] = (),
    ) -> RoutePolicy:
        en, dis = set(enable), set(disable)
        updated = []
        for leg in self.legs:
            flag = leg.enabled
            if leg.leg_id in en:
                flag = True
            if leg.leg_id in dis:
                flag = False
            updated.append(replace(leg, enabled=flag))
        return replace(self, legs=updated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "name": self.name,
            "description": self.description,
            "source_prefix": self.source_prefix,
            "legs": [leg.to_dict() for leg in self.legs],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoutePolicy:
        return cls(
            route_id=str(data["route_id"]),
            name=str(data.get("name", data["route_id"])),
            description=str(data.get("description", "")),
            source_prefix=data.get("source_prefix"),
            legs=[LegRule.from_dict(item) for item in data.get("legs", ())],
        )


def list_policies(profiles_dir: Path = PROFILES_DIR) -> list[Path]:
    if not profiles_dir.is_dir():
        return []
    return sorted(profiles_dir.glob("*.json"))


def load_policy(ref: str | Path, *, profiles_dir: Path = PROFILES_DIR) -> RoutePolicy:
    """Load a ``RoutePolicy`` by JSON path or profile stem in ``route_profiles/``."""
    p = Path(ref)
    if not p.is_file():
        candidate = profiles_dir / (p.name if p.suffix == ".json" else f"{ref}.json")
        if candidate.is_file():
            p = candidate
    if not p.is_file():
        raise FileNotFoundError(f"route policy not found: {ref}")
    return RoutePolicy.from_dict(json.loads(p.read_text()))


def format_policy_list(profiles_dir: Path = PROFILES_DIR) -> str:
    lines = ["## Route Profiles"]
    for p in list_policies(profiles_dir):
        pol = load_policy(p)
        lines.append(f"- `{pol.route_id}` ({p.name}): {pol.name} [{len(pol.enabled_legs())}/{len(pol.legs)} legs]")
    lines.append("")
    lines.append("## Registered Skills")
    for entry in list_skills():
        lines.append(f"- `{entry.skill_id}` ({entry.mode}): {entry.description}")
    return "\n".join(lines) + "\n"


def check_leg_expect(
    expect: Mapping[str, Any],
    after: Mapping[str, Any],
    before: Mapping[str, Any] | None = None,
) -> list[str]:
    """Validate post-leg RAM assertions; return list of failure descriptions."""
    errors: list[str] = []
    if not expect:
        return errors
    for key in ("indoors", "dark_world", "has_control"):
        if key in expect and bool(after[key]) != bool(expect[key]):
            errors.append(f"{key}={after[key]} != {expect[key]}")
    if "room_id" in expect:
        want, got, base = _parse_int(expect["room_id"]), int(after["room_id"]), int(after["room_base_id"])
        if (base != want) if want < 0x100 else (got != want):
            errors.append(f"room_id=0x{got:04X} (base 0x{base:02X}) != 0x{want:02X}")
    for key in ("screen_id", "follower"):
        if key in expect and int(after[key]) != _parse_int(expect[key]):
            errors.append(f"{key}={after[key]} != {expect[key]}")
    if "min_hp" in expect and int(after["hp"]) < _parse_int(expect["min_hp"]):
        errors.append(f"hp={after['hp']} < min_hp={expect['min_hp']}")
    for key in ("max_hp", "sword", "lamp", "boots", "progress"):
        if key in expect and int(after[key]) < _parse_int(expect[key]):
            errors.append(f"{key}={after[key]} < {expect[key]}")
    for exp_key, state_key in (("pendants_mask", "pendants"), ("crystals_mask", "crystals")):
        if exp_key in expect:
            mask = _parse_int(expect[exp_key])
            if (int(after[state_key]) & mask) != mask:
                errors.append(f"{state_key}=0x{int(after[state_key]):02X} missing mask 0x{mask:02X}")
    if "keys_delta" in expect and before is not None:
        b_k = 0 if int(before["keys"]) == 0xFF else int(before["keys"])
        a_k = 0 if int(after["keys"]) == 0xFF else int(after["keys"])
        want_d = _parse_int(expect["keys_delta"])
        if (a_k - b_k) < want_d:
            errors.append(f"keys_delta={a_k - b_k} < {want_d}")
    return errors


class _LegSession:
    """Lightweight protocol-compatible session passed to dynamic skill/beam executors."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.actions: list[np.ndarray] = []
        self.rollout_restores: int = 0

    @property
    def frame(self) -> int:
        return len(self.actions)

    @property
    def frame_count(self) -> int:
        return len(self.actions)

    @property
    def em(self) -> Any:
        return getattr(self.env, "em", None)

    @property
    def data(self) -> Any:
        return getattr(self.env, "data", None)

    def get_ram(self) -> np.ndarray:
        return np.asarray(self.env.get_ram(), dtype=np.uint8)

    def wram(self) -> bytes:
        data = getattr(self.env, "data", None)
        memory = getattr(data, "memory", None)
        blocks = getattr(memory, "blocks", None)
        if blocks is not None and 0x7E0000 in blocks:
            return blocks[0x7E0000]
        return bytes(self.get_ram())

    def snapshot(self, *, refresh: bool = True) -> Any:
        from alttp.ram import read_snapshot

        return read_snapshot(self.get_ram())

    def inventory(self) -> Any:
        from alttp.ram import read_inventory

        return read_inventory(self.get_ram())

    def summary(self) -> dict[str, Any]:
        return read_ram_summary(self.get_ram())

    def step(self, action: Any, *_args: Any, **_kwargs: Any) -> Any:
        vec = np.asarray(action, dtype=np.int8).reshape((SNES_BUTTONS,))
        out = self.env.step(vec)
        self.actions.append(vec.copy())
        return out

    def step_actions(self, actions: Any, reason: str = "") -> Any:
        arr = np.asarray(actions, dtype=np.int8)
        if arr.size == 0:
            return self.snapshot()
        for row in arr:
            self.step(row, reason)
        return self.snapshot()

    def save_state(self) -> bytes:
        return bytes(self.env.em.get_state())

    def load_state(self, state: bytes) -> Any:
        self.env.em.set_state(state)
        self.rollout_restores += 1
        return self.snapshot()

    def restore_state(self, state: bytes, *, keep_frames: int | None = None) -> None:
        self.env.em.set_state(state)
        self.rollout_restores += 1
        if keep_frames is not None:
            del self.actions[keep_frames:]


def _resolve_tape_path(target: str) -> Path:
    p = Path(target)
    if p.is_file():
        return p
    alt = GAME_DIR / p
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"tape target not found: {target}")


def _load_static_leg_actions(leg: LegRule) -> np.ndarray:
    path = _resolve_tape_path(leg.target)
    arr = load_actions_array(path)
    start = int(leg.params.get("start_frame", 0))
    end = leg.params.get("end_frame")
    end_idx = len(arr) if end is None else int(end)
    if not (0 <= start <= end_idx <= len(arr)):
        raise ValueError(
            f"leg {leg.leg_id!r}: slice [{start}:{end_idx}] out of bounds for {len(arr)} frames"
        )
    return np.ascontiguousarray(arr[start:end_idx], dtype=np.int8)


def _execute_leg(env: Any, leg: LegRule) -> tuple[np.ndarray, int]:
    """Run one leg on ``env``, returning ``(actions_int8_N12, rollout_restores)``."""
    if leg.mode in ("prefix", "override"):
        actions = _load_static_leg_actions(leg)
        for act in actions:
            env.step(act)
        return actions, 0

    executor = resolve_executor(leg.target)
    session = _LegSession(env)
    result = executor(session, **leg.params) if leg.params else executor(session)

    if session.actions:
        actions = normalize_actions(np.stack(session.actions))
        restores = session.rollout_restores + int(getattr(result, "rollout_restores", 0))
        return actions, restores

    returned = getattr(result, "actions", result)
    if returned is not None and not isinstance(returned, (bool, int, str, dict)):
        actions = normalize_actions(returned)
        for act in actions:
            env.step(act)
        restores = session.rollout_restores + int(getattr(result, "rollout_restores", 0))
        return actions, restores

    return np.zeros((0, SNES_BUTTONS), dtype=np.int8), session.rollout_restores


def _compute_policy_coverage(leg_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {m: 0 for m in sorted(VALID_MODES)}
    for row in leg_rows:
        mode = str(row["mode"])
        counts[mode] = counts.get(mode, 0) + int(row["frames"])
    total = sum(counts.values()) or 1
    return {
        mode: {"frames": n, "share": round(n / total, 4)}
        for mode, n in counts.items()
        if n > 0 or mode in ("prefix", "skill", "beam", "override")
    }


def _try_checkpoint_seed(
    legs: Sequence[LegRule],
    checkpoint_dir: Path | None,
) -> tuple[int, list[np.ndarray], Path | None]:
    """Find the longest static prefix whose checkpoint matches its prefix tape SHA-256."""
    if checkpoint_dir is None:
        return 0, [], None
    meta_path = checkpoint_dir / "checkpoint_meta.json"
    if not meta_path.is_file():
        return 0, [], None
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return 0, [], None
    recorded: Mapping[str, str] = meta.get("leg_prefix_sha256") or {}

    best_count = 0
    best_chunks: list[np.ndarray] = []
    best_state: Path | None = None
    running: list[np.ndarray] = []

    for idx, leg in enumerate(legs):
        if leg.mode not in ("prefix", "override"):
            break
        chunk = _load_static_leg_actions(leg)
        running.append(chunk)
        combined = np.concatenate(running, axis=0) if running else np.zeros((0, SNES_BUTTONS), dtype=np.int8)
        prefix_hash = tape_sha256(combined)
        state_path = checkpoint_dir / f"leg_{leg.leg_id}_leave.state"
        if recorded.get(leg.leg_id) == prefix_hash and state_path.is_file():
            best_count = idx + 1
            best_chunks = list(running)
            best_state = state_path
        else:
            break
    return best_count, best_chunks, best_state


def _make_leg_record(
    leg: LegRule, start_frame: int, end_frame: int, state: Mapping[str, Any],
    expect_errors: list[str], restores: int, seeded: bool = False,
) -> dict[str, Any]:
    out = {
        "leg_id": leg.leg_id, "name": leg.name, "mode": leg.mode, "target": leg.target,
        "from_location": leg.from_location, "to_location": leg.to_location,
        "start_frame": start_frame, "end_frame": end_frame,
        "frames": end_frame - start_frame, "seconds": round((end_frame - start_frame) / FPS, 3),
        "indoors": bool(state["indoors"]), "dark_world": bool(state["dark_world"]),
        "expect_ok": len(expect_errors) == 0, "expect_errors": expect_errors,
        "rollout_restores": restores, "checkpoint_seeded": seeded,
    }
    for k in ("room_id", "room_base_id", "screen_id", "x", "y", "layer", "hp", "max_hp",
              "sword", "lamp", "keys", "pendants", "crystals", "progress"):
        out[k] = int(state[k])
    return out


def build_policy_chain(
    policy: RoutePolicy,
    *,
    stem: Path | str,
    checkpoint_dir: Path | None = None,
    stop_after: str | None = None,
    verify_replay: bool = True,
    env_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Compile enabled legs into ``<stem>.npz`` + ``<stem>.json`` and verify from power-on."""
    from retro_harness.env import read_state_bytes

    started = time.monotonic()
    out_stem = Path(stem)
    if out_stem.suffix in (".npz", ".json"):
        out_stem = out_stem.with_suffix("")
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    legs = policy.enabled_legs(stop_after=stop_after)
    if not legs:
        raise ValueError(f"policy {policy.route_id!r} has no enabled legs")

    rom_sha1 = USA_ROM_SHA1
    rom_vanilla = True
    if env_factory is None:
        rom_sha1, rom_vanilla = verify_rom_sha1()

    seeded_count, seeded_chunks, seed_state_path = _try_checkpoint_seed(legs, checkpoint_dir)

    env = env_factory() if env_factory is not None else prepare_power_on_env()
    all_chunks: list[np.ndarray] = []
    leg_records: list[dict[str, Any]] = []
    ckpt_meta: dict[str, str] = {}
    total_restores = 0
    cursor = 0

    try:
        if seeded_count > 0 and seed_state_path is not None and hasattr(env, "em"):
            env.em.set_state(read_state_bytes(seed_state_path))
            for idx in range(seeded_count):
                leg = legs[idx]
                chunk = seeded_chunks[idx]
                start_f = cursor
                cursor += len(chunk)
                all_chunks.append(chunk)
                # Intermediate seeded states are inspected from their own checkpoint when available.
                st_path = checkpoint_dir / f"leg_{leg.leg_id}_leave.state"  # type: ignore[operator]
                if idx == seeded_count - 1:
                    snap = read_ram_summary(env.get_ram())
                else:
                    saved_now = env.em.get_state()
                    env.em.set_state(read_state_bytes(st_path))
                    snap = read_ram_summary(env.get_ram())
                    env.em.set_state(saved_now)
                errs = check_leg_expect(leg.expect, snap)
                if errs:
                    raise RuntimeError(
                        f"seeded leg {leg.leg_id!r} failed expect: {'; '.join(errs)}"
                    )
                leg_records.append(_make_leg_record(leg, start_f, cursor, snap, errs, 0, seeded=True))
                ckpt_meta[leg.leg_id] = tape_sha256(np.concatenate(all_chunks, axis=0))

        for leg in legs[seeded_count:]:
            before = read_ram_summary(env.get_ram())
            start_f = cursor
            chunk, restores = _execute_leg(env, leg)
            total_restores += restores
            cursor += len(chunk)
            all_chunks.append(chunk)

            after = read_ram_summary(env.get_ram())
            errs = check_leg_expect(leg.expect, after, before)
            leg_records.append(_make_leg_record(leg, start_f, cursor, after, errs, restores))
            if errs:
                raise RuntimeError(
                    f"leg {leg.leg_id!r} failed post-leg assertions: {'; '.join(errs)}"
                )

            if checkpoint_dir is not None and hasattr(env, "em") and hasattr(env.em, "get_state"):
                save_checkpoint(
                    checkpoint_dir / f"leg_{leg.leg_id}_leave.state",
                    env.em.get_state(),
                )
                ckpt_meta[leg.leg_id] = tape_sha256(np.concatenate(all_chunks, axis=0))

        final_state = read_ram_summary(env.get_ram())
        build_endpoint = endpoint_digest(env)
    finally:
        env.close()

    actions = (
        np.ascontiguousarray(np.concatenate(all_chunks, axis=0), dtype=np.int8)
        if all_chunks
        else np.zeros((0, SNES_BUTTONS), dtype=np.int8)
    )
    digest_tape = tape_sha256(actions)

    if checkpoint_dir is not None and ckpt_meta:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "checkpoint_meta.json").write_text(
            json.dumps(
                {"tape_sha256": digest_tape, "leg_prefix_sha256": ckpt_meta},
                indent=2,
            )
            + "\n"
        )

    npz_path = out_stem.with_suffix(".npz")
    np.savez_compressed(npz_path, actions=actions)

    proof: dict[str, Any] | None = None
    if verify_replay:
        proof = replay_tape_chain(
            actions,
            expected_endpoint_sha256=build_endpoint,
            check_zero_deaths=True,
            env_factory=env_factory,
        )

    ledger: dict[str, Any] = {
        "kind": "alttp_master_tape", "schema_version": 1,
        "route_id": policy.route_id, "name": policy.name, "description": policy.description,
        "stem": str(out_stem), "tape_sha256": digest_tape, "endpoint_sha256": build_endpoint,
        "rom_sha1": rom_sha1, "rom_vanilla": rom_vanilla,
        "total_frames": int(len(actions)), "total_clock": format_rta(len(actions) / FPS),
        "policy_coverage": _compute_policy_coverage(leg_records),
        "rollout_restores": total_restores, "checkpoint_seeded_legs": seeded_count,
        "legs": leg_records, "final_state": final_state, "proof": proof,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "build_seconds": round(time.monotonic() - started, 2),
    }
    json_path = out_stem.with_suffix(".json")
    json_path.write_text(json.dumps(ledger, indent=2) + "\n")

    if verify_replay and proof is not None and not proof["success"]:
        raise RuntimeError(
            f"power-on replay proof failed for {out_stem}: "
            f"endpoint_matches={proof['endpoint_matches']} deaths={proof['deaths']} "
            f"loads={proof['state_loads']} writes={proof['ram_writes']}"
        )
    return ledger


def ab_test_leg(
    policy: RoutePolicy,
    leg_id: str,
    *,
    checkpoint_dir: Path | str,
    candidate_target: str | None = None,
    candidate_params: Mapping[str, Any] | None = None,
    candidate_mode: str | None = None,
    env_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Compare baseline leg vs candidate executor from the exact predecessor checkpoint."""
    from retro_harness.env import read_state_bytes

    ckpt_root = Path(checkpoint_dir)
    enabled = policy.enabled_legs()
    idx = next((i for i, l in enumerate(enabled) if l.leg_id == leg_id), None)
    if idx is None:
        raise KeyError(f"leg {leg_id!r} not in enabled legs of {policy.route_id!r}")

    base_leg = enabled[idx]
    cand_leg = replace(
        base_leg,
        mode=candidate_mode or base_leg.mode,
        target=candidate_target or base_leg.target,
        params=dict(candidate_params) if candidate_params is not None else dict(base_leg.params),
    )

    pred_state: bytes | None = None
    pred_id: str | None = None
    if idx > 0:
        pred_id = enabled[idx - 1].leg_id
        pred_path = ckpt_root / f"leg_{pred_id}_leave.state"
        if not pred_path.is_file():
            raise FileNotFoundError(
                f"predecessor checkpoint missing: {pred_path}; build with --checkpoint-dir first"
            )
        pred_state = read_state_bytes(pred_path)

    def _run_one(rule: LegRule) -> dict[str, Any]:
        env = env_factory() if env_factory is not None else prepare_power_on_env()
        try:
            if pred_state is not None:
                env.em.set_state(pred_state)
            before = read_ram_summary(env.get_ram())
            actions, restores = _execute_leg(env, rule)
            after = read_ram_summary(env.get_ram())
            errs = check_leg_expect(rule.expect, after, before)
            return {
                "mode": rule.mode,
                "target": rule.target,
                "frames": int(len(actions)),
                "seconds": round(len(actions) / FPS, 3),
                "expect_ok": len(errs) == 0,
                "expect_errors": errs,
                "rollout_restores": restores,
                "hp": int(after["hp"]),
                "room_id": int(after["room_id"]),
                "screen_id": int(after["screen_id"]),
                "endpoint_sha256": endpoint_digest(env),
            }
        finally:
            env.close()

    baseline = _run_one(base_leg)
    candidate = _run_one(cand_leg)
    delta_frames = candidate["frames"] - baseline["frames"]
    verdict = "PASS" if candidate["expect_ok"] else "FAIL"
    return {
        "route_id": policy.route_id, "leg_id": leg_id, "predecessor_leg_id": pred_id,
        "baseline": baseline, "candidate": candidate,
        "delta_frames": delta_frames, "delta_seconds": round(delta_frames / FPS, 3),
        "faster": delta_frames < 0, "verdict": verdict,
    }


__all__ = [
    "PROFILES_DIR", "VALID_MODES", "LegRule", "RoutePolicy", "ab_test_leg",
    "build_policy_chain", "check_leg_expect", "format_policy_list", "list_policies", "load_policy",
]
