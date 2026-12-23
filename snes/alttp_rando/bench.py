"""Isolated-subprocess multi-seed ALTTP Randomizer benchmark & baseline comparator.

Runs each seed in an isolated subprocess (one SNES ROM per process), aggregates
checks, items, frames, pass rate, live compliance, and optional ``verify_poweron``
results, and supports ``--out`` and ``--compare`` baseline diffs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from alttp_rando.paths import RECORDINGS_DIR, REPO_ROOT

DEFAULT_MANIFEST_PATH = REPO_ROOT / "roms" / "alttp_rando" / "manifest.json"
DEFAULT_BENCH_DIR = RECORDINGS_DIR / "bench"


@dataclass(frozen=True)
class BenchSeedTarget:
    """Normalized seed descriptor used by the multi-seed benchmark."""

    idx: int | None
    seed_id: str
    rom_path: Path
    spoiler_path: Path | None = None
    state_path: Path | None = None
    mode: str = "open"
    seed_hash: str = ""


@dataclass
class SeedBenchResult:
    """Structured benchmark outcome for one seed subprocess."""

    seed_id: str
    idx: int | None
    rom_path: str
    mode: str
    status: str  # "ok" | "timeout" | "error"
    outcome_class: str
    steps_requested: int
    steps_executed: int
    steps_succeeded: int
    steps_failed: int
    pass_rate: float
    checks_count: int
    checks_collected: list[str]
    items_count: int
    items_gained: list[str]
    regions_visited_count: int
    pendants_count: int
    crystals_count: int
    ganon_defeated: bool
    boot_frames: int
    total_frames: int
    wall_s: float
    stopped_reason: str
    final_region: str = ""
    live_mode: bool = False
    live_compliant: bool = False
    max_frame_stall_ms: float = 0.0
    realtime_ratio: float = 0.0
    tape_path: str | None = None
    verify_poweron: dict[str, Any] | None = None
    top_failure_reasons: list[tuple[str, int]] = field(default_factory=list)
    partial_progress_recovered: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["top_failure_reasons"] = [{"reason": r, "count": c} for r, c in self.top_failure_reasons]
        return d


@dataclass
class BenchmarkReport:
    """Aggregate multi-seed benchmark report."""

    timestamp_utc: str
    config: dict[str, Any]
    seeds: list[SeedBenchResult] = field(default_factory=list)
    totals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "timestamp_utc": self.timestamp_utc,
            "config": dict(self.config),
            "totals": dict(self.totals),
            "seeds": [s.to_dict() for s in self.seeds],
        }


def parse_seed_spec(spec: str) -> list[int]:
    """Parse comma-separated indices and inclusive ranges (e.g. ``'1,2,4-5'``)."""
    indices: list[int] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"Invalid seed range: {part!r}")
            indices.extend(range(lo, hi + 1))
        else:
            indices.append(int(part))
    return list(dict.fromkeys(indices))


def classify_seed_outcome(seed: SeedBenchResult | Mapping[str, Any]) -> str:
    if isinstance(seed, Mapping):
        status, stopped = str(seed.get("status", "")), str(seed.get("stopped_reason", ""))
        executed, requested = int(seed.get("steps_executed", 0)), int(seed.get("steps_requested", 0))
    else:
        status, stopped = seed.status, seed.stopped_reason
        executed, requested = seed.steps_executed, seed.steps_requested
    if status == "timeout":
        return "hard_timeout"
    if status == "error":
        return "error"
    if stopped in ("victory", "credits", "ganon_defeated"):
        return "victory"
    if stopped == "max_steps_reached" and executed >= requested:
        return "completed_horizon"
    if stopped == "time_budget_reached":
        return "budget_stop"
    if stopped == "no_reachable_goals":
        return "exhausted_frontier"
    return "other"


def _resolve_repo_path(raw: str | Path, *, base_dir: Path | None = None) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    if base_dir is not None and (base_dir / path).exists():
        return (base_dir / path).resolve()
    return (REPO_ROOT / path).resolve()


def _fallback_discover_seeds(
    *, manifest_path: Path = DEFAULT_MANIFEST_PATH, seed_spec: str | None = None, roms: Sequence[Path] | None = None
) -> list[BenchSeedTarget]:
    if roms:
        out: list[BenchSeedTarget] = []
        for idx, raw in enumerate(roms, start=1):
            rom_path = _resolve_repo_path(raw)
            sid = rom_path.parent.name if rom_path.parent.name.startswith("seed_") else rom_path.stem
            if any(t.seed_id == sid for t in out):
                sid = f"{sid}_{idx}"
            spoiler = rom_path.parent / "spoiler.json"
            out.append(
                BenchSeedTarget(
                    idx=idx,
                    seed_id=sid,
                    rom_path=rom_path,
                    spoiler_path=spoiler.resolve() if spoiler.is_file() else None,
                )
            )
        return out

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}; pass --rom or --manifest.")
    raw_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw_entries.get("seeds", raw_entries) if isinstance(raw_entries, dict) else raw_entries
    if not isinstance(entries, list):
        raise ValueError(f"Expected JSON list in {manifest_path}")

    wanted = parse_seed_spec(seed_spec) if seed_spec else []
    wanted_set = set(wanted) if wanted else None
    by_idx: dict[int, BenchSeedTarget] = {}
    for entry in entries:
        idx = int(entry["idx"])
        if wanted_set is not None and idx not in wanted_set:
            continue
        rom_path = _resolve_repo_path(entry["rom_path"], base_dir=manifest_path.parent)
        raw_spoiler = entry.get("spoiler_path")
        spoiler_path = (
            _resolve_repo_path(raw_spoiler, base_dir=manifest_path.parent)
            if raw_spoiler
            else (rom_path.parent / "spoiler.json")
        )
        by_idx[idx] = BenchSeedTarget(
            idx=idx,
            seed_id=str(entry.get("seed_id") or f"seed_{idx}"),
            rom_path=rom_path,
            spoiler_path=spoiler_path if spoiler_path.is_file() else None,
            mode=str(entry.get("mode") or "open"),
            seed_hash=str(entry.get("seed_hash") or entry.get("hash") or ""),
        )
    if wanted:
        missing = [i for i in wanted if i not in by_idx]
        if missing:
            raise ValueError(f"Seed indices not found in {manifest_path}: {missing}")
        return [by_idx[i] for i in wanted]
    return [by_idx[i] for i in sorted(by_idx)]


def discover_bench_seeds(
    *, manifest_path: Path = DEFAULT_MANIFEST_PATH, seed_spec: str | None = None, roms: Sequence[Path] | None = None
) -> list[BenchSeedTarget]:
    """Discover seeds via ``alttp_rando.seed.discover_seeds()`` with manifest fallback."""
    try:
        from alttp_rando.seed import discover_seeds as seed_discover
    except ImportError:
        seed_discover = None
    if callable(seed_discover):
        entries = seed_discover(
            manifest_path=manifest_path, seed_spec=seed_spec, roms=list(roms) if roms else None
        )
        return [
            BenchSeedTarget(
                idx=getattr(e, "idx", None),
                seed_id=str(getattr(e, "seed_id", "")),
                rom_path=Path(getattr(e, "rom_path")),
                spoiler_path=Path(e.spoiler_path) if getattr(e, "spoiler_path", None) else None,
                state_path=Path(e.state_path) if getattr(e, "state_path", None) else None,
                mode=str(getattr(e, "mode", "open") or "open"),
                seed_hash=str(getattr(e, "seed_hash", "") or ""),
            )
            for e in entries
        ]
    return _fallback_discover_seeds(manifest_path=manifest_path, seed_spec=seed_spec, roms=roms)


def _resolve_spoiler_override(target: BenchSeedTarget, spoiler_dir: Path | None) -> Path | None:
    if spoiler_dir is None:
        return None
    if spoiler_dir.is_file():
        return spoiler_dir.resolve()
    candidates = [
        spoiler_dir / target.seed_id / "spoiler.json",
        spoiler_dir / f"{target.seed_id}_spoiler.json",
        spoiler_dir / f"{target.seed_id}.json",
    ]
    if target.idx is not None:
        candidates.append(spoiler_dir / f"seed_{target.idx}" / "spoiler.json")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return target.spoiler_path


def _parse_json_stdout(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Empty stdout from alttp_rando subprocess")
    for candidate in (text, text[text.find("{") :] if "{" in text else ""):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError("Could not parse JSON report from alttp_rando subprocess stdout")


def _terminate_process_group(proc: subprocess.Popen[str], *, grace_s: float = 2.0) -> tuple[str, str]:
    for sig, timeout_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            out, err = proc.communicate(timeout=timeout_s)
            return out or "", err or ""
        except subprocess.TimeoutExpired:
            continue
    proc.kill()
    try:
        out, err = proc.communicate(timeout=2.0)
        return out or "", err or ""
    except subprocess.TimeoutExpired:
        return "", ""


def _read_progress_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _build_seed_result_from_payload(
    target: BenchSeedTarget,
    payload: Mapping[str, Any],
    *,
    steps_requested: int,
    wall_s: float,
    status: str = "ok",
    stopped_reason_override: str | None = None,
    tape_path: Path | None = None,
    verify_result: dict[str, Any] | None = None,
    partial_progress_recovered: bool = False,
    error: str = "",
) -> SeedBenchResult:
    steps = list(payload.get("steps") or ())
    executed = int(payload.get("steps_executed", len(steps)))
    succeeded = int(
        payload.get("steps_succeeded", sum(1 for s in steps if isinstance(s, Mapping) and s.get("success")))
    )
    failed = int(payload.get("steps_failed", executed - succeeded))
    fail_counter: Counter[str] = Counter(
        str(s.get("detail") or "unknown")
        for s in steps
        if isinstance(s, Mapping) and not s.get("success")
    )
    checks = [str(c) for c in (payload.get("checks_collected") or ())]
    items = [str(i) for i in (payload.get("items_gained") or ())]
    exec_summary = payload.get("execution_summary") or {}
    stopped = (
        stopped_reason_override
        if stopped_reason_override is not None
        else str(payload.get("stopped_reason") or "unknown")
    )
    outcome = classify_seed_outcome(
        {
            "status": status,
            "stopped_reason": stopped,
            "steps_executed": executed,
            "steps_requested": steps_requested,
        }
    )
    return SeedBenchResult(
        seed_id=target.seed_id,
        idx=target.idx,
        rom_path=str(target.rom_path),
        mode=str(payload.get("mode") or target.mode),
        status=status,
        outcome_class=outcome,
        steps_requested=int(steps_requested),
        steps_executed=executed,
        steps_succeeded=succeeded,
        steps_failed=failed,
        pass_rate=round(succeeded / executed, 4) if executed > 0 else 0.0,
        checks_count=len(checks),
        checks_collected=checks,
        items_count=len(items),
        items_gained=items,
        regions_visited_count=len(payload.get("regions_visited") or ()),
        pendants_count=int(payload.get("pendants_count", 0)),
        crystals_count=int(payload.get("crystals_count", 0)),
        ganon_defeated=bool(payload.get("ganon_defeated", False)),
        boot_frames=int(payload.get("boot_frames", 0)),
        total_frames=int(payload.get("total_frames", 0)),
        wall_s=round(wall_s, 3),
        stopped_reason=stopped,
        final_region=str(payload.get("final_region") or ""),
        live_mode=bool(payload.get("live_mode", False)),
        live_compliant=bool(exec_summary.get("live_compliant", False)),
        max_frame_stall_ms=round(float(exec_summary.get("max_frame_stall_ms", 0.0) or 0.0), 3),
        realtime_ratio=round(float(exec_summary.get("realtime_ratio", 0.0) or 0.0), 4),
        tape_path=str(tape_path) if tape_path is not None else payload.get("tape_path"),
        verify_poweron=verify_result,
        top_failure_reasons=fail_counter.most_common(3),
        partial_progress_recovered=partial_progress_recovered,
        error=error,
    )


def _empty_seed_result(
    target: BenchSeedTarget,
    *,
    status: str,
    steps_requested: int,
    wall_s: float,
    stopped_reason: str,
    error: str,
) -> SeedBenchResult:
    return SeedBenchResult(
        seed_id=target.seed_id,
        idx=target.idx,
        rom_path=str(target.rom_path),
        mode=target.mode,
        status=status,
        outcome_class=classify_seed_outcome(
            {
                "status": status,
                "stopped_reason": stopped_reason,
                "steps_executed": 0,
                "steps_requested": steps_requested,
            }
        ),
        steps_requested=int(steps_requested),
        steps_executed=0,
        steps_succeeded=0,
        steps_failed=0,
        pass_rate=0.0,
        checks_count=0,
        checks_collected=[],
        items_count=0,
        items_gained=[],
        regions_visited_count=0,
        pendants_count=0,
        crystals_count=0,
        ganon_defeated=False,
        boot_frames=0,
        total_frames=0,
        wall_s=round(wall_s, 3),
        stopped_reason=stopped_reason,
        error=error,
    )


def _run_verify_subprocess(
    rom_path: Path,
    tape_path: Path,
    *,
    python_executable: str,
    env: dict[str, str],
    timeout: float,
    require_clear: bool = False,
) -> dict[str, Any]:
    cmd = [python_executable, "-m", "alttp_rando.verify_poweron", str(rom_path), str(tape_path)]
    if require_clear:
        cmd.append("--require-clear")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc, grace_s=2.0)
        return {"ok": False, "error": f"verify_poweron timeout after {timeout:.0f}s"}
    if proc.returncode != 0:
        return {"ok": False, "error": (stderr or stdout).strip()[:400]}
    try:
        return _parse_json_stdout(stdout)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}


def run_seed_subprocess(
    target: BenchSeedTarget,
    *,
    steps: int = 10,
    timeout: float = 180.0,
    live_mode: bool = False,
    pace_realtime: bool = False,
    spoiler_dir: Path | None = None,
    verify_poweron: bool = False,
    require_clear: bool = False,
    record_dir: Path | None = None,
    python_executable: str = sys.executable,
) -> SeedBenchResult:
    """Execute one seed in an isolated subprocess and optionally verify its power-on tape."""
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    env.setdefault("SDL_AUDIODRIVER", "dummy")
    env.setdefault("PYGLET_HEADLESS", "1")

    with tempfile.TemporaryDirectory(prefix=f"alttp_rando_bench_{target.seed_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        progress_path = tmp_path / "progress.json"
        tape_path: Path | None = None
        if record_dir is not None:
            record_dir.mkdir(parents=True, exist_ok=True)
            tape_path = record_dir / f"{target.seed_id}.npz"
        elif verify_poweron:
            tape_path = tmp_path / f"{target.seed_id}.npz"

        cmd = [
            python_executable, "-m", "alttp_rando",
            "--rom", str(target.rom_path),
            "--mode", target.mode,
            "--seed-id", target.seed_id,
            "--steps", str(steps),
            "--progress-file", str(progress_path),
            "--json",
        ]
        if tape_path is not None:
            cmd.extend(["--record", str(tape_path)])
        if live_mode:
            cmd.append("--live")
        if pace_realtime:
            cmd.append("--pace-60hz")
        resolved_spoiler = _resolve_spoiler_override(target, spoiler_dir)
        if resolved_spoiler is not None:
            cmd.extend(["--spoiler", str(resolved_spoiler)])
        if timeout > 20.0:
            cmd.extend(["--max-seconds", f"{max(10.0, timeout - 15.0):.1f}"])

        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc, grace_s=2.0)
            wall_s = time.monotonic() - t0
            recovered = _read_progress_file(progress_path)
            if recovered is not None:
                return _build_seed_result_from_payload(
                    target, recovered, steps_requested=steps, wall_s=wall_s, status="timeout",
                    stopped_reason_override="timeout",
                    tape_path=tape_path if (tape_path and tape_path.is_file()) else None,
                    partial_progress_recovered=True,
                    error=f"subprocess timeout after {timeout:.0f}s (recovered partial progress)",
                )
            return _empty_seed_result(
                target, status="timeout", steps_requested=steps, wall_s=wall_s,
                stopped_reason="timeout", error=f"subprocess timeout after {timeout:.0f}s",
            )

        wall_s = time.monotonic() - t0
        if proc.returncode != 0:
            recovered = _read_progress_file(progress_path)
            err_tail = (stderr or stdout).strip()[-400:]
            if recovered is not None:
                return _build_seed_result_from_payload(
                    target, recovered, steps_requested=steps, wall_s=wall_s, status="error",
                    stopped_reason_override="error",
                    tape_path=tape_path if (tape_path and tape_path.is_file()) else None,
                    partial_progress_recovered=True, error=f"exit {proc.returncode}: {err_tail}",
                )
            return _empty_seed_result(
                target, status="error", steps_requested=steps, wall_s=wall_s,
                stopped_reason="error", error=f"exit {proc.returncode}: {err_tail}",
            )

        try:
            payload = _parse_json_stdout(stdout)
        except ValueError as exc:
            return _empty_seed_result(
                target, status="error", steps_requested=steps, wall_s=wall_s,
                stopped_reason="parse_error", error=str(exc),
            )

        verify_res: dict[str, Any] | None = None
        if verify_poweron and tape_path is not None and tape_path.is_file():
            verify_res = _run_verify_subprocess(
                target.rom_path, tape_path, python_executable=python_executable,
                env=env, timeout=max(60.0, timeout), require_clear=require_clear,
            )
        return _build_seed_result_from_payload(
            target, payload, steps_requested=steps, wall_s=wall_s, status="ok",
            tape_path=tape_path if (record_dir is not None and tape_path and tape_path.is_file()) else None,
            verify_result=verify_res,
        )


def aggregate_totals(results: Sequence[SeedBenchResult]) -> dict[str, Any]:
    """Compute aggregate totals across all benchmarked seeds."""
    n = len(results)
    steps_exec = sum(r.steps_executed for r in results)
    steps_ok = sum(r.steps_succeeded for r in results)
    total_checks = sum(r.checks_count for r in results)
    total_items = sum(r.items_count for r in results)
    fail_counter: Counter[str] = Counter()
    for r in results:
        for reason, cnt in r.top_failure_reasons:
            fail_counter[reason] += cnt
    return {
        "seeds_total": n,
        "seeds_ok": sum(1 for r in results if r.status == "ok"),
        "steps_executed": steps_exec,
        "steps_succeeded": steps_ok,
        "overall_pass_rate": round(steps_ok / steps_exec, 4) if steps_exec > 0 else 0.0,
        "total_checks": total_checks,
        "mean_checks": round(total_checks / n, 2) if n > 0 else 0.0,
        "total_items": total_items,
        "mean_items": round(total_items / n, 2) if n > 0 else 0.0,
        "total_frames": sum(r.total_frames for r in results),
        "verified_poweron_count": sum(
            1 for r in results if isinstance(r.verify_poweron, Mapping) and r.verify_poweron.get("ok")
        ),
        "clears_count": sum(
            1 for r in results
            if r.ganon_defeated or (isinstance(r.verify_poweron, Mapping) and r.verify_poweron.get("clear_verified"))
        ),
        "live_compliant_count": sum(1 for r in results if r.live_compliant),
        "total_wall_s": round(sum(r.wall_s for r in results), 3),
        "top_failure_reasons": [{"reason": r, "count": c} for r, c in fail_counter.most_common(5)],
    }


def run_benchmark(
    targets: Sequence[BenchSeedTarget],
    *,
    steps: int = 10,
    parallel: int = 1,
    timeout: float = 180.0,
    live_mode: bool = False,
    pace_realtime: bool = False,
    spoiler_dir: Path | None = None,
    verify_poweron: bool = False,
    require_clear: bool = False,
    record_dir: Path | None = None,
    runner_fn: Any | None = None,
) -> BenchmarkReport:
    """Execute a multi-seed benchmark across ``targets`` using ``parallel`` workers."""
    workers = max(1, int(parallel))
    exec_one = runner_fn or run_seed_subprocess
    kw = dict(
        steps=steps, timeout=timeout, live_mode=live_mode, pace_realtime=pace_realtime,
        spoiler_dir=spoiler_dir, verify_poweron=verify_poweron, require_clear=require_clear,
        record_dir=record_dir,
    )
    ordered: dict[int, SeedBenchResult] = {}
    if workers == 1 or len(targets) <= 1:
        for pos, target in enumerate(targets):
            ordered[pos] = exec_one(target, **kw)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(exec_one, target, **kw): pos for pos, target in enumerate(targets)}
            for fut in as_completed(futs):
                ordered[futs[fut]] = fut.result()

    results = [ordered[i] for i in range(len(targets))]
    return BenchmarkReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        config={
            "steps": int(steps), "parallel": workers, "timeout": float(timeout),
            "live_mode": bool(live_mode), "pace_realtime": bool(pace_realtime),
            "spoiler_dir": str(spoiler_dir) if spoiler_dir is not None else None,
            "verify_poweron": bool(verify_poweron), "require_clear": bool(require_clear),
            "record_dir": str(record_dir) if record_dir is not None else None,
        },
        seeds=results,
        totals=aggregate_totals(results),
    )


def format_report(report: BenchmarkReport) -> str:
    t = report.totals
    lines = [
        f"ALTTP Rando Benchmark ({t.get('seeds_ok', 0)}/{t.get('seeds_total', 0)} ok, "
        f"checks={t.get('total_checks', 0)} [mean {t.get('mean_checks', 0.0):.2f}], "
        f"items={t.get('total_items', 0)}, pass_rate={t.get('overall_pass_rate', 0.0) * 100.0:.1f}%, "
        f"frames={t.get('total_frames', 0)}, verified={t.get('verified_poweron_count', 0)}, "
        f"wall={t.get('total_wall_s', 0.0):.1f}s)",
    ]
    for s in report.seeds:
        v_tag = ""
        if isinstance(s.verify_poweron, Mapping):
            v_tag = " verify=OK" if s.verify_poweron.get("ok") else " verify=FAIL"
        lines.append(
            f"  {s.seed_id:10s} [{s.status:7s}/{s.outcome_class:17s}] "
            f"steps={s.steps_succeeded}/{s.steps_executed} checks={s.checks_count:2d} "
            f"items={s.items_count:2d} frames={s.total_frames:6d} wall={s.wall_s:5.1f}s{v_tag}"
        )
    return "\n".join(lines)


def compare_reports(current: BenchmarkReport, baseline_payload: Mapping[str, Any]) -> str:
    """Format a compact baseline comparison between ``current`` and a saved JSON report."""
    cur_t, base_t = current.totals, baseline_payload.get("totals") or {}
    d_checks = int(cur_t.get("total_checks", 0)) - int(base_t.get("total_checks", 0))
    d_items = int(cur_t.get("total_items", 0)) - int(base_t.get("total_items", 0))
    d_pass = (float(cur_t.get("overall_pass_rate", 0.0)) - float(base_t.get("overall_pass_rate", 0.0))) * 100.0
    d_frames = int(cur_t.get("total_frames", 0)) - int(base_t.get("total_frames", 0))
    d_ver = int(cur_t.get("verified_poweron_count", 0)) - int(base_t.get("verified_poweron_count", 0))
    lines = [
        "Comparison vs baseline:",
        f"  checks: {d_checks:+d}, items: {d_items:+d}, pass_rate: {d_pass:+.1f}pp, "
        f"frames: {d_frames:+d}, verified_poweron: {d_ver:+d}",
    ]
    base_by_id = {
        str(s.get("seed_id")): s for s in (baseline_payload.get("seeds") or ()) if isinstance(s, Mapping)
    }
    for s in current.seeds:
        b = base_by_id.get(s.seed_id)
        if b is None:
            lines.append(f"  {s.seed_id}: NEW (checks={s.checks_count}, items={s.items_count})")
            continue
        dc, di = s.checks_count - int(b.get("checks_count", 0)), s.items_count - int(b.get("items_count", 0))
        if dc != 0 or di != 0 or s.status != b.get("status"):
            lines.append(f"  {s.seed_id}: checks {dc:+d}, items {di:+d}, status {b.get('status')}->{s.status}")
    return "\n".join(lines)


def resolve_bench_out_path(out_arg: Path | str, *, bench_dir: Path = DEFAULT_BENCH_DIR) -> Path:
    path = Path(out_arg)
    return path if (path.is_absolute() or path.parent != Path(".")) else (bench_dir / path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alttp_rando.bench",
        description="Run multi-seed isolated-subprocess ALTTP Rando benchmarks.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Seed manifest.json path.")
    parser.add_argument("--seeds", default=None, help="Seed indices/ranges (e.g. '1-5' or '1,3,5').")
    parser.add_argument("--rom", action="append", default=[], type=Path, help="Explicit seed ROM path(s).")
    parser.add_argument("--steps", type=int, default=10, help="Steps per seed (default: 10).")
    parser.add_argument("--parallel", type=int, default=1, help="Parallel seed subprocesses (default: 1).")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-seed timeout in seconds (default: 180).")
    parser.add_argument("--live", action="store_true", help="Run seeds in strict --live mode.")
    parser.add_argument("--pace-60hz", action="store_true", help="Enable --pace-60hz in --live mode.")
    parser.add_argument("--spoiler-dir", default=None, type=Path, help="Optional directory/file of spoiler.json files.")
    parser.add_argument("--verify-poweron", action="store_true", help="Record and verify each seed tape via verify_poweron.")
    parser.add_argument("--require-clear", action="store_true", help="Pass --require-clear to verify_poweron.")
    parser.add_argument("--record-dir", default=None, type=Path, help="Optional directory to persist per-seed .npz tapes.")
    parser.add_argument("--out", default=None, type=Path, help="Write aggregate benchmark report JSON to path.")
    parser.add_argument("--compare", default=None, type=Path, help="Compare against a previously saved benchmark JSON.")
    parser.add_argument("--json", action="store_true", help="Print full benchmark report JSON to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    targets = discover_bench_seeds(manifest_path=args.manifest, seed_spec=args.seeds, roms=args.rom or None)
    report = run_benchmark(
        targets, steps=args.steps, parallel=args.parallel, timeout=args.timeout,
        live_mode=args.live, pace_realtime=args.pace_60hz, spoiler_dir=args.spoiler_dir,
        verify_poweron=args.verify_poweron, require_clear=args.require_clear, record_dir=args.record_dir,
    )
    if args.out is not None:
        out_path = resolve_bench_out_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
        if args.compare is not None:
            cmp_path = args.compare if args.compare.is_file() else (DEFAULT_BENCH_DIR / args.compare)
            print()
            print(compare_reports(report, json.loads(cmp_path.read_text(encoding="utf-8"))))
    return 0


__all__ = [
    "BenchSeedTarget", "BenchmarkReport", "DEFAULT_BENCH_DIR", "DEFAULT_MANIFEST_PATH",
    "SeedBenchResult", "aggregate_totals", "build_parser", "classify_seed_outcome",
    "compare_reports", "discover_bench_seeds", "format_report", "main",
    "parse_seed_spec", "resolve_bench_out_path", "run_benchmark", "run_seed_subprocess",
]


if __name__ == "__main__":
    sys.exit(main())
