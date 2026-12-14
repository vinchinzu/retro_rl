"""Solve Mike Tyson's Punch-Out!! (NES) bouts continuously from cold power-on.

Usage:
    PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \\
      uv run python nes/punch_out/scripts/solve_circuit.py --start-opp 0 --end-opp 13 --jobs 4

All segment action tapes are saved under ``nes/punch_out/recordings/circuit/``
as pure ``(N, 9)`` NES int8 action arrays so the entire run can be stitched and
replayed from cold power-on (``retro.State.NONE``, 0 state loads, 0 RAM writes).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro

from punch_out.paths import GAME, GAME_DIR, RECORDINGS_DIR
from punch_out.ram import ADDR_FIGHT_FLAG, ADDR_HEALTH, ADDR_OPP_HEALTH, ADDR_OPP_ID, ADDR_ROUND
from punch_out.solver import (
    OPPONENTS,
    advance_to_next_bout,
    record_cold_boot_to_bout0,
    solve_bout,
)
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.search import RetroGameFactory, read_ram, replay_and_record
from retro_harness.segment_runner import configure_headless, save_rgb_png, write_json_report


def _save_dev_state(path: Path, state_bytes: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(state_bytes))


def _load_dev_state(path: Path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def _opp_meta(opp_id: int) -> tuple[str, str, str]:
    for oid, slug, name, circuit in OPPONENTS:
        if oid == opp_id:
            return slug, name, circuit
    return f"opp_{opp_id:02d}", f"Opponent {opp_id}", "unknown"


def run_circuit(
    *,
    start_opp: int = 0,
    end_opp: int = 13,
    jobs: int = 4,
    out_dir: Path | None = None,
    force_resolve: bool = False,
) -> dict[str, Any]:
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    configure_headless()
    jobs = min(4, max(1, int(jobs)))

    root = out_dir or (RECORDINGS_DIR / "circuit")
    tapes_dir = root / "tapes"
    states_dir = root / "dev_states"
    shots_dir = root / "screenshots"
    for d in (root, tapes_dir, states_dir, shots_dir):
        d.mkdir(parents=True, exist_ok=True)

    add_custom_integrations(GAME_DIR)
    env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode="rgb_array")
    factory = RetroGameFactory(GAME, game_dir=GAME_DIR, state=None)

    reports: list[dict[str, Any]] = []
    t_all = time.monotonic()

    try:
        # Step 0: Cold power-on -> Bout 0 clock live
        boot_tape_path = tapes_dir / "00_boot.npy"
        bout0_state_path = states_dir / "bout_00_start.state"

        if start_opp == 0 and (force_resolve or not boot_tape_path.exists() or not bout0_state_path.exists()):
            print("=== Cold power-on -> Bout 0 (Glass Joe) ===", flush=True)
            boot_actions, boot_info = record_cold_boot_to_bout0(env)
            np.save(boot_tape_path, boot_actions)
            _save_dev_state(bout0_state_path, env.em.get_state())
            save_rgb_png(env.em.get_screen(), shots_dir / "bout_00_start.png")
            print(f"BOOT DONE: {boot_info}", flush=True)
        else:
            start_state_file = states_dir / f"bout_{start_opp:02d}_start.state"
            if not start_state_file.exists():
                raise SystemExit(f"Missing dev checkpoint {start_state_file}; run from an earlier --start-opp")
            env.reset()
            env.em.set_state(_load_dev_state(start_state_file))
            ram = read_ram(env)
            print(
                f"=== Resuming at Bout {start_opp} (opp_id={ram[ADDR_OPP_ID]} mac={ram[ADDR_HEALTH]} opp={ram[ADDR_OPP_HEALTH]}) ===",
                flush=True,
            )

        # Solve each bout sequentially
        for opp_id in range(start_opp, end_opp + 1):
            slug, name, circuit = _opp_meta(opp_id)
            bout_tape_path = tapes_dir / f"bout_{opp_id:02d}_{slug}.npy"
            trans_tape_path = tapes_dir / f"trans_{opp_id:02d}_to_{opp_id + 1:02d}.npy"
            next_state_path = states_dir / f"bout_{opp_id + 1:02d}_start.state"
            post_bout_state_path = states_dir / f"bout_{opp_id:02d}_won.state"

            if not force_resolve and bout_tape_path.exists() and (
                (opp_id == 13 and post_bout_state_path.exists())
                or (opp_id < 13 and trans_tape_path.exists() and next_state_path.exists())
            ):
                print(f"=== Bout {opp_id:02d} {name} ({circuit}): ALREADY SOLVED, advancing checkpoint ===", flush=True)
                target_st = post_bout_state_path if opp_id == 13 else next_state_path
                env.em.set_state(_load_dev_state(target_st))
                reports.append({"opp_id": opp_id, "name": name, "won": True, "cached": True})
                continue

            print(f"\n=== Solving Bout {opp_id:02d}: {name} ({circuit.upper()}) ===", flush=True)
            save_rgb_png(env.em.get_screen(), shots_dir / f"bout_{opp_id:02d}_{slug}_start.png")
            won, bout_actions, rep = solve_bout(env, factory, opp_id, jobs=jobs, verbose=True)
            rep["name"] = name
            rep["slug"] = slug
            rep["circuit"] = circuit
            reports.append(rep)

            save_rgb_png(
                env.em.get_screen(),
                shots_dir / f"bout_{opp_id:02d}_{slug}_{'won' if won else 'fail'}.png",
            )
            print(
                f"=== Bout {opp_id:02d} {name}: won={won} outcome={rep['outcome']} "
                f"frames={rep['frames']} dt={rep['elapsed_s']}s final_opp_id={rep['final_opp_id']} ===",
                flush=True,
            )

            if not won:
                write_json_report(root / "circuit_progress.json", {"reports": reports})
                break

            np.save(bout_tape_path, bout_actions)
            _save_dev_state(post_bout_state_path, env.em.get_state())

            if opp_id < 13:
                next_slug, next_name, _ = _opp_meta(opp_id + 1)
                print(f"  Advancing post-bout -> Bout {opp_id + 1:02d} ({next_name})...", flush=True)
                trans_actions, ok = advance_to_next_bout(env, opp_id + 1, max_frames=6500)
                ram_next = read_ram(env)
                print(
                    f"  Transition ok={ok} frames={len(trans_actions)} "
                    f"opp_id={ram_next[ADDR_OPP_ID]} f4={ram_next[ADDR_FIGHT_FLAG]} "
                    f"mac={ram_next[ADDR_HEALTH]} opp={ram_next[ADDR_OPP_HEALTH]}",
                    flush=True,
                )
                if not ok:
                    save_rgb_png(env.em.get_screen(), shots_dir / f"trans_{opp_id:02d}_stuck.png")
                    write_json_report(root / "circuit_progress.json", {"reports": reports})
                    break
                np.save(trans_tape_path, trans_actions)
                _save_dev_state(next_state_path, env.em.get_state())
                save_rgb_png(env.em.get_screen(), shots_dir / f"bout_{opp_id + 1:02d}_{next_slug}_entry.png")

            write_json_report(root / "circuit_progress.json", {"reports": reports})
    finally:
        env.close()

    summary = {
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "bouts_attempted": len(reports),
        "bouts_won": sum(1 for r in reports if r.get("won")),
        "reports": reports,
    }
    write_json_report(root / "circuit_progress.json", summary)
    print(f"\nCIRCUIT SUMMARY: won={summary['bouts_won']}/{summary['bouts_attempted']} in {summary['elapsed_s']}s")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start-opp", type=int, default=0)
    p.add_argument("--end-opp", type=int, default=13)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    res = run_circuit(
        start_opp=args.start_opp,
        end_opp=args.end_opp,
        jobs=args.jobs,
        out_dir=args.out_dir,
        force_resolve=args.force,
    )
    raise SystemExit(0 if res["bouts_won"] == res["bouts_attempted"] else 1)


if __name__ == "__main__":
    main()
