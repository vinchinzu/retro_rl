"""Pass-rate soak: play a route slice from one state under several idle delays, in parallel.

Each delay idles N frames before the first step, which rolls different encounters.
Practice tool only (it loads a state). Example:

    uv run python snes/earthbound/scripts/soak.py --state TwosonEntry \
        --start GrindPRVPrep --stop GrindPRVPrep --delays 0,7,19,31 --jobs 2 \
        --set 'GrindPRVPrep.min_money=200' --max-frames 45000
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


class _FrameCap(Exception):
    pass


def _one(job: dict) -> dict:
    from retro_harness.env import read_state_bytes
    from snes.earthbound import bot

    out = Path(job["out"]) / f"d{job['delay']}"
    r = bot.EarthBoundRunner(output=out, record_tape=False)
    path = Path(job["state"])
    if not path.is_file():
        path = bot.GAME.state_path(job["state"])
    raw = path.read_bytes()
    r.env.em.set_state(read_state_bytes(path) if raw[:2] == b"\x1f\x8b" else raw)
    r.env.data.update_ram()
    r.ram = bot.read_wram(r.env)
    r.snap = bot.observe(r.ram)
    inner = r.tick

    def capped(held=()):
        if job["max_frames"] and r.frame >= job["max_frames"]:
            raise _FrameCap
        return inner(held)

    r.tick = capped
    play = r.play_step

    def snapped(step):
        """Keep the state from just before any step that fails or hits the cap (repro, never a pin)."""
        before, f0 = r.env.em.get_state(), r.frame
        name = out / f"fail_{step.get('id', step['kind'])}_f{f0}.state"
        try:
            o = play(step)
        except _FrameCap:
            name.write_bytes(before)
            raise
        if not o.passed:
            name.write_bytes(before)
        return o

    r.play_step = snapped
    res = {"delay": job["delay"], "ok": False, "step": None, "reason": "stop_not_reached"}
    route = [{**st, **job["set"].get(str(st.get("id", st["kind"])), {})} for st in bot.ROUTES[job["route"]]]
    run_log = {"retries": 0, "wipe_recoveries": [], "steps": []}
    capped_out = False
    try:
        with open(out / "log.txt", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            for _ in range(job["delay"]):
                r.tick()
            reached = bot.play_route(r, route, run_log, start_step=job["start"], stop_step=job["stop"])
    except _FrameCap:
        capped_out, reached = True, False
    if run_log["steps"]:
        last = run_log["steps"][-1]
        res.update(step=last["id"], reason=last["reason"], ok=reached and last["passed"] and last["id"] == job["stop"])
    if capped_out:
        res.update(reason="frame_cap", ok=False)
    res.update(retries=run_log["retries"], wipe_recoveries=run_log["wipe_recoveries"])
    s = r.snap
    m = s.party[0] if s.party else None
    res.update(frames=r.frame, battles=r.battles_won, pos=[s.leader_x, s.leader_y], cash=s.cash, bank=s.bank)
    if m:
        res.update(lv=m.level, hp=f"{m.hp}/{m.max_hp}", pp=f"{m.pp}/{m.max_pp}")
    r.screenshot("final.png")
    r.close()
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True, help="Pin name or state file path")
    p.add_argument("--route", default="m7")
    p.add_argument("--start", required=True)
    p.add_argument("--stop", required=True)
    p.add_argument("--delays", default="0,7,19,31")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=0, help="Per-seed frame cap (0 = none)")
    p.add_argument("--set", action="append", default=[], metavar="STEP.KEY=JSON")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    sets: dict[str, dict] = {}
    for item in a.set:
        lhs, val = item.split("=", 1)
        sid, key = lhs.split(".", 1)
        sets.setdefault(sid, {})[key] = json.loads(val)
    out = a.out or Path(tempfile.mkdtemp(prefix="eb_soak_"))
    jobs = [
        {"state": a.state, "route": a.route, "start": a.start, "stop": a.stop, "delay": int(d),
         "max_frames": a.max_frames, "set": sets, "out": str(out)}
        for d in a.delays.split(",")
    ]
    good = 0
    with ProcessPoolExecutor(max_workers=a.jobs, max_tasks_per_child=1) as ex:
        for res in ex.map(_one, jobs):
            good += res["ok"]
            print(json.dumps(res), flush=True)
    print(f"PASS {good}/{len(jobs)} logs={out}")
    return 0 if good == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
