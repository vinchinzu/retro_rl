"""Run the Zelda II M3 isolated segment: NorthPalaceExit -> Rauru Shield Spell.

Uses ``retro_harness.segments`` (``run_policy`` + ``SegmentStore``) to verify
repeatable Clean clears with a hard timeout and automatic Failure Pack capture.

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \\
  uv run python nes/zelda_ii/scripts/run_rauru_shield.py --trials 3
```
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from retro_harness.env import get_available_states, make_env, reset_obs, save_state
from retro_harness.nes import nes_idle_action
from retro_harness.segment_runner import (
    configure_headless,
    save_rgb_png,
    write_json_report,
)
from retro_harness.segments import SegmentStore, run_policy
from zelda_ii.paths import GAME, GAME_DIR, RECORDINGS_DIR
from zelda_ii.ram import read_snapshot
from zelda_ii.rauru import (
    SEGMENT_MAX_FRAMES,
    SETTLE_FRAMES,
    STALL_FRAMES,
    RauruShieldPolicy,
    eval_rauru_shield,
)

DEFAULT_STATE = "NorthPalaceExit"
CLEAR_STATE = "RauruShield"
SEGMENT_NAME = "rauru_shield"


def run_rauru_shield(
    *,
    state_name: str = DEFAULT_STATE,
    max_frames: int = SEGMENT_MAX_FRAMES,
    out_dir: Path | None = None,
    save_clear: bool = True,
    trials: int = 1,
) -> dict[str, Any]:
    """Run ``trials`` deterministic rollouts from ``state_name`` to Shield spell."""
    configure_headless()
    available = get_available_states(GAME, GAME_DIR)
    if state_name not in available:
        raise SystemExit(f"missing state {state_name}; have {available[:12]}")

    out = out_dir or (RECORDINGS_DIR / SEGMENT_NAME)
    out.mkdir(parents=True, exist_ok=True)
    store = SegmentStore(RECORDINGS_DIR / "segments")

    trial_reports = [
        _run_one(
            state_name=state_name,
            max_frames=max_frames,
            out=out,
            store=store,
            save_clear=save_clear and trial == 1,
            trial=trial,
        )
        for trial in range(1, trials + 1)
    ]
    successes = sum(1 for r in trial_reports if r["success"])
    last = trial_reports[-1]
    report: dict[str, Any] = {
        "success": successes == trials,
        "trials": trials,
        "successes": successes,
        "start_state": state_name,
        "clear_state": CLEAR_STATE if save_clear and successes > 0 else None,
        "shield_learned": bool((last.get("end") or {}).get("has_shield")),
        "end": last.get("end"),
        "trial_reports": trial_reports,
        "notes": (
            "NorthPalaceExit -> West Hyrule road (0 encounters) -> Rauru Town -> "
            "Shield lady invite -> Wise Man basement -> Shield spell ($077B == 1)."
        ),
    }
    write_json_report(out / f"{SEGMENT_NAME}.json", report)
    end = last.get("end") or {}
    print(
        f"outcome={'success' if report['success'] else 'fail'} "
        f"{successes}/{trials} last_frames={last['frames']} "
        f"shield={end.get('has_shield')} area={end.get('area')} "
        f"hp={end.get('health')} reason={last.get('reason')}"
    )
    return report


def _run_one(
    *,
    state_name: str,
    max_frames: int,
    out: Path,
    store: SegmentStore,
    save_clear: bool,
    trial: int,
) -> dict[str, Any]:
    env = make_env(GAME, state_name, GAME_DIR, render_mode="rgb_array")
    prefix = f"t{trial:02d}"
    screenshots: list[str] = []
    saved: list[str] = []
    try:
        obs, _ = reset_obs(env)
        start_state = env.em.get_state()
        start_snap = read_snapshot(env.get_ram())
        screenshots.append(save_rgb_png(obs, out / f"{prefix}_0000_start.png").name)

        policy = RauruShieldPolicy()
        res = run_policy(
            env,
            start_state,
            policy,
            eval_rauru_shield,
            max_frames=max_frames,
            stall_frames=STALL_FRAMES,
            system="nes",
            user_ctx=policy,
            failure_pack_dir=out / f"{prefix}_failure_pack",
            snapshot_fn=lambda ram: read_snapshot(ram).as_dict(),
            capture_rgb=True,
        )

        if res.done:
            for _ in range(SETTLE_FRAMES):
                obs, *_ = env.step(nes_idle_action())
            screenshots.append(
                save_rgb_png(obs, out / f"{prefix}_{res.frames:04d}_clear.png").name
            )
            if save_clear:
                saved.append(save_state(env, GAME_DIR, GAME, CLEAR_STATE).name)
                store.save(
                    SEGMENT_NAME,
                    res.actions,
                    env.em.get_state(),
                    meta={
                        "start_state": state_name,
                        "clear_state": CLEAR_STATE,
                        "shield_learned": True,
                        "health": read_snapshot(env.get_ram()).health,
                    },
                )
        end_snap = read_snapshot(env.get_ram())
    finally:
        env.close()

    return {
        "success": res.done,
        "reason": res.reason,
        "trial": trial,
        "frames": res.frames,
        "best_score": round(res.best_score, 3),
        "start": start_snap.as_dict(),
        "end": end_snap.as_dict(),
        "reasons": dict(policy.reasons),
        "saved_states": saved,
        "screenshots": screenshots,
        "failure_pack": str(res.failure_pack.out_dir) if res.failure_pack else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default=DEFAULT_STATE)
    parser.add_argument("--max-frames", type=int, default=SEGMENT_MAX_FRAMES)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    report = run_rauru_shield(
        state_name=args.state,
        max_frames=args.max_frames,
        out_dir=args.out_dir,
        save_clear=not args.no_save,
        trials=args.trials,
    )
    raise SystemExit(0 if report["success"] else 1)


if __name__ == "__main__":
    main()
