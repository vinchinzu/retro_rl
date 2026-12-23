"""Semantic speed-plan builder and audio/frame resampler for Chrono Trigger videos.

Builds a contiguous, human-auditable ``speed_plan.json`` over ``[0, total_frames)``
from a verified ``report.json`` (and optional ``battles.json``):

- Keeps opening, key cutscenes, climax bosses, and the entire Lavos finale +
  Ending #2 / Credits at 1.0x by default.
- Speeds up boring/repetitive fights (Giant's Claw grind loops, trash mobs,
  long non-climax fights, flee encounters) at 2.0x (auto-scaling if needed).
- Applies a subtle speedup (e.g. 1.25x) to field/overworld transitions, menus,
  shops, and travel.
- Keeps the on-screen **emulated frame count** and **final timer** faithful to
  the underlying emulated run by emitting fixed-60fps video while stamping each
  frame with its true emulated ``frame_index`` and guaranteeing the exact final
  emulated frame lands at the end of the video.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from snes.chrono_trigger.route import ROUTE

CLIMAX_BOSS_ROWS = frozenset({
    "MagusBoss",
    "BlackTyranoBoss",
    "GigaGaiaBoss",
    "GolemTwinsBoss",
    "LavosInnerBoss",
    "LavosCoreBoss",
})

STORY_BOSS_ROWS = frozenset({
    "Yakra",
    "DragonTank",
    "Guardian",
    "RSeries",
    "Heckran",
    "Zombor",
    "MasaMuneAndBlade",
    "Nizbel",
    "SlashBoss",
    "FleaBoss",
    "OzzieBoss",
    "Nizbel2Boss",
    "BeastsNest_MudImp",
    "DaltonBoss",
    "OP_LavosLoss",
    "BB_GolemBoss",
    "BB_DaltonPlus",
})

ENDING_ROW_PREFIX = "End_"
ENDING_ROWS = frozenset({
    "EpochTo1999",
    "EpochCrashLavos",
    "LavosShell_Walk",
    "LavosShell_Enter",
    "LavosInnerBoss",
    "LavosCoreBoss",
})

TRANSITION_KINDS = frozenset({
    "exit",
    "go",
    "walk",
    "press",
    "wait",
    "shop",
    "outfit",
    "use_item",
    "time_travel",
    "fly",
    "swap_party",
    "config_fast",
})


@dataclass(frozen=True)
class SpeedConfig:
    """Target speeds per semantic category and optional max video duration."""

    target_hours: float = 9.5
    fps: float = 60.0
    opening_speed: float = 1.0
    ending_speed: float = 1.0
    cutscene_speed: float = 1.0
    climax_boss_speed: float = 1.0
    story_boss_speed: float = 1.0
    boring_fight_speed: float = 2.0
    grind_fight_speed: float = 2.0
    transition_speed: float = 1.25
    min_segment_frames: int = 120
    auto_fit: bool = True

    def speed_for(self, category: str) -> float:
        return {
            "opening": self.opening_speed,
            "ending": self.ending_speed,
            "cutscene": self.cutscene_speed,
            "climax_boss": self.climax_boss_speed,
            "story_boss": self.story_boss_speed,
            "boring_fight": self.boring_fight_speed,
            "grind_fight": self.grind_fight_speed,
            "transition": self.transition_speed,
        }.get(category, 1.0)


@dataclass
class SpeedSegment:
    """Contiguous emulated frame span [start_frame, end_frame) with one speed."""

    start_frame: int
    end_frame: int
    speed: float
    category: str
    label: str

    @property
    def emu_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "emu_frames": self.emu_frames,
            "speed": round(self.speed, 4),
            "category": self.category,
            "label": self.label,
        }


def format_clock_hms(frames: int, fps: float = 60.0) -> str:
    total_sec = int(max(0, frames) // fps) if fps > 0 else 0
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def extract_battle_spans(battles_path: Path | None) -> list[tuple[int, int]]:
    """Extract contiguous [start_frame, end_frame) intervals where mode == 'battle'."""
    if battles_path is None or not battles_path.is_file():
        return []
    events = json.loads(battles_path.read_text())
    spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end = 0
    for ev in events:
        if ev.get("mode") == "battle":
            f = int(ev["frame"])
            if cur_start is None:
                cur_start = f
            cur_end = f
        elif cur_start is not None:
            end_f = max(cur_end + 1, int(ev["frame"]))
            spans.append((cur_start, end_f))
            cur_start = None
    if cur_start is not None:
        spans.append((cur_start, cur_end + 1))
    return spans


def _route_kind_map() -> dict[str, str]:
    return {row["id"]: str(row.get("kind", "")) for row in ROUTE}


def _classify_row_non_battle(
    row_id: str,
    row_idx: int,
    first_gate_idx: int,
    ending_start_idx: int,
    row_kind: str,
) -> str:
    if row_idx <= first_gate_idx:
        return "opening"
    if row_idx >= ending_start_idx or row_id.startswith(ENDING_ROW_PREFIX) or row_id in ENDING_ROWS:
        return "ending"
    if row_id.startswith("GC_"):
        return "grind_fight"
    if row_kind in TRANSITION_KINDS:
        return "transition"
    return "cutscene"


def _classify_battle(row_id: str, row_idx: int, first_gate_idx: int) -> str:
    if row_idx <= first_gate_idx:
        return "opening"
    if row_id in CLIMAX_BOSS_ROWS:
        return "climax_boss"
    if row_id in STORY_BOSS_ROWS:
        return "story_boss"
    if row_id.startswith("GC_"):
        return "grind_fight"
    return "boring_fight"


def _build_raw_atoms(
    rows: list[dict[str, Any]],
    battle_spans: list[tuple[int, int]],
    total_frames: int,
) -> list[tuple[int, int, str, str]]:
    """Split [0, total_frames) into (start, end, category, label) atoms."""
    ids = [r["id"] for r in rows]
    first_gate_idx = ids.index("FirstGate") if "FirstGate" in ids else min(44, len(ids) - 1)
    ending_start_idx = (
        ids.index("EpochTo1999")
        if "EpochTo1999" in ids
        else ids.index("EpochCrashLavos")
        if "EpochCrashLavos" in ids
        else len(ids)
    )
    kind_map = _route_kind_map()

    atoms: list[tuple[int, int, str, str]] = []
    b_idx = 0
    n_b = len(battle_spans)
    prev_end = 0
    for idx, row in enumerate(rows):
        r0 = prev_end
        r1 = min(int(row["end_frame"]), total_frames)
        prev_end = r1
        if r1 <= r0:
            continue
        rid = str(row["id"])
        rkind = kind_map.get(rid, "")
        non_b_cat = _classify_row_non_battle(rid, idx, first_gate_idx, ending_start_idx, rkind)
        b_cat = _classify_battle(rid, idx, first_gate_idx)

        while b_idx < n_b and battle_spans[b_idx][1] <= r0:
            b_idx += 1

        cursor = r0
        j = b_idx
        while j < n_b and battle_spans[j][0] < r1:
            bs0, bs1 = battle_spans[j]
            ov0, ov1 = max(cursor, bs0), min(r1, bs1)
            if ov0 > cursor:
                atoms.append((cursor, ov0, non_b_cat, rid))
            if ov1 > ov0:
                atoms.append((ov0, ov1, b_cat, f"{rid}:battle"))
            cursor = max(cursor, ov1)
            if bs1 <= r1:
                j += 1
            else:
                break
        if cursor < r1:
            atoms.append((cursor, r1, non_b_cat, rid))
        b_idx = j

    if prev_end < total_frames:
        atoms.append((prev_end, total_frames, "ending", "tail"))
    return atoms


def _coalesce_atoms(
    atoms: list[tuple[int, int, str, str]],
    speeds: dict[str, float],
    min_segment_frames: int,
) -> list[SpeedSegment]:
    """Merge adjacent segments with matching speed+category and absorb tiny blips."""
    merged: list[SpeedSegment] = []
    for s0, s1, cat, label in atoms:
        if s1 <= s0:
            continue
        spd = max(1.0, float(speeds.get(cat, 1.0)))
        if merged and merged[-1].category == cat and abs(merged[-1].speed - spd) < 1e-6:
            merged[-1].end_frame = s1
        else:
            merged.append(SpeedSegment(s0, s1, spd, cat, label))

    if min_segment_frames <= 0 or len(merged) <= 1:
        return merged

    # Absorb tiny blips (< min_segment_frames) into neighbor unless ending/opening
    changed = True
    while changed and len(merged) > 1:
        changed = False
        out: list[SpeedSegment] = []
        for seg in merged:
            if (
                out
                and seg.emu_frames < min_segment_frames
                and seg.category not in {"opening", "ending", "climax_boss"}
            ):
                out[-1].end_frame = seg.end_frame
                changed = True
            elif out and out[-1].category == seg.category and abs(out[-1].speed - seg.speed) < 1e-6:
                out[-1].end_frame = seg.end_frame
                changed = True
            else:
                out.append(seg)
        merged = out
    return merged


def count_output_frames(segments: list[SpeedSegment], total_frames: int) -> int:
    """Exact output frame count produced by ``sample_schedule``."""
    return len(sample_schedule(segments, total_frames))


def sample_schedule(
    segments: list[SpeedSegment],
    total_frames: int,
) -> list[tuple[int, float, str]]:
    """Return ordered ``(emu_frame_idx, speed, category)`` to emit at fixed 60fps.

    ``emu_frame_idx`` is 0-based in ``0..total_frames-1``; HUD displays
    ``frame_index = emu_frame_idx + 1`` so the last frame shows ``total_frames``
    and the exact final emulated timer.
    """
    if total_frames <= 0:
        return []
    schedule: list[tuple[int, float, str]] = []
    for seg in segments:
        s0 = max(0, seg.start_frame)
        s1 = min(total_frames, seg.end_frame)
        if s1 <= s0:
            continue
        spd = max(1.0, float(seg.speed))
        pos = float(s0)
        last_emitted = schedule[-1][0] if schedule else -1
        while True:
            idx = int(pos)
            if idx >= s1:
                break
            if idx > last_emitted:
                schedule.append((idx, spd, seg.category))
                last_emitted = idx
            pos += spd
    if not schedule or schedule[-1][0] != total_frames - 1:
        last_seg = segments[-1] if segments else SpeedSegment(0, total_frames, 1.0, "ending", "end")
        schedule.append((total_frames - 1, max(1.0, last_seg.speed), last_seg.category))
    return schedule


def _estimate_seconds(atoms: list[tuple[int, int, str, str]], speeds: dict[str, float], fps: float) -> float:
    return sum((s1 - s0) / max(1.0, speeds.get(cat, 1.0)) for s0, s1, cat, _ in atoms) / fps


def build_speed_plan(
    report_path: Path,
    *,
    battles_path: Path | None = None,
    config: SpeedConfig | None = None,
    mode: str = "speedup",
) -> dict[str, Any]:
    """Create a complete speed plan JSON structure for a verified Chrono Trigger run."""
    cfg = config or SpeedConfig()
    report = json.loads(report_path.read_text())
    total_frames = int(report["frames"])
    rows = list(report["rows"])
    if battles_path is None:
        candidate = report_path.parent / "battles.json"
        if candidate.is_file():
            battles_path = candidate
    battle_spans = extract_battle_spans(battles_path)
    atoms = _build_raw_atoms(rows, battle_spans, total_frames)

    if mode == "1x":
        speeds = {
            "opening": 1.0,
            "ending": 1.0,
            "cutscene": 1.0,
            "climax_boss": 1.0,
            "story_boss": 1.0,
            "boring_fight": 1.0,
            "grind_fight": 1.0,
            "transition": 1.0,
        }
    else:
        speeds = {
            "opening": cfg.opening_speed,
            "ending": cfg.ending_speed,
            "cutscene": cfg.cutscene_speed,
            "climax_boss": cfg.climax_boss_speed,
            "story_boss": cfg.story_boss_speed,
            "boring_fight": cfg.boring_fight_speed,
            "grind_fight": cfg.grind_fight_speed,
            "transition": cfg.transition_speed,
        }
        target_s = cfg.target_hours * 3600.0
        if cfg.auto_fit and target_s > 0:
            # Escalate gently in strict priority order until under target_hours.
            # Never accelerates opening or ending/credits.
            ladder: list[tuple[str, float]] = [
                ("grind_fight", 2.5),
                ("grind_fight", 3.0),
                ("boring_fight", 2.25),
                ("transition", 1.35),
                ("boring_fight", 2.5),
                ("transition", 1.5),
                ("story_boss", 1.25),
                ("story_boss", 1.5),
                ("cutscene", 1.15),
                ("cutscene", 1.25),
                ("climax_boss", 1.25),
            ]
            for cat, cap in ladder:
                if _estimate_seconds(atoms, speeds, cfg.fps) <= target_s:
                    break
                if speeds[cat] < cap:
                    # Interpolate exact needed speed inside [speeds[cat], cap]
                    cat_frames = sum(s1 - s0 for s0, s1, c, _ in atoms if c == cat)
                    if cat_frames <= 0:
                        continue
                    cur_s = _estimate_seconds(atoms, speeds, cfg.fps)
                    other_s = cur_s - (cat_frames / speeds[cat]) / cfg.fps
                    needed_cat_s = max(1.0, target_s - other_s)
                    needed_spd = (cat_frames / cfg.fps) / needed_cat_s
                    speeds[cat] = round(min(cap, max(speeds[cat], needed_spd)), 3)

    segments = _coalesce_atoms(atoms, speeds, cfg.min_segment_frames)
    # Verify exact coverage [0, total_frames)
    if segments:
        segments[0].start_frame = 0
        segments[-1].end_frame = total_frames
        for i in range(1, len(segments)):
            segments[i].start_frame = segments[i - 1].end_frame

    schedule = sample_schedule(segments, total_frames)
    out_frames = len(schedule)
    out_sec = out_frames / cfg.fps
    emu_sec = total_frames / cfg.fps

    cat_summary: dict[str, dict[str, Any]] = {}
    for seg in segments:
        entry = cat_summary.setdefault(
            seg.category,
            {"segments": 0, "emu_frames": 0, "est_out_frames": 0.0, "speeds": set()},
        )
        entry["segments"] += 1
        entry["emu_frames"] += seg.emu_frames
        entry["est_out_frames"] += seg.emu_frames / seg.speed
        entry["speeds"].add(round(seg.speed, 3))
    summary_clean = {
        cat: {
            "segments": v["segments"],
            "emu_frames": v["emu_frames"],
            "emu_minutes": round(v["emu_frames"] / cfg.fps / 60.0, 2),
            "out_minutes": round(v["est_out_frames"] / cfg.fps / 60.0, 2),
            "speeds": sorted(v["speeds"]),
        }
        for cat, v in sorted(cat_summary.items(), key=lambda kv: -kv[1]["emu_frames"])
    }

    return {
        "mode": mode,
        "source_report": str(report_path.resolve()),
        "fps": cfg.fps,
        "config": asdict(cfg),
        "category_speeds": {k: round(v, 3) for k, v in speeds.items()},
        "emulated_frames": total_frames,
        "emulated_seconds": round(emu_sec, 3),
        "emulated_hours": round(emu_sec / 3600.0, 4),
        "final_timer": format_clock_hms(total_frames, cfg.fps),
        "output_frames": out_frames,
        "output_seconds": round(out_sec, 3),
        "output_hours": round(out_sec / 3600.0, 4),
        "output_timer": format_clock_hms(out_frames, cfg.fps),
        "sub_10h": out_sec < 10.0 * 3600.0,
        "final_emulated_frame_preserved": bool(schedule and schedule[-1][0] == total_frames - 1),
        "category_summary": summary_clean,
        "segments": [s.to_dict() for s in segments],
    }


def load_segments_from_plan(plan: dict[str, Any]) -> list[SpeedSegment]:
    return [
        SpeedSegment(
            start_frame=int(s["start_frame"]),
            end_frame=int(s["end_frame"]),
            speed=float(s["speed"]),
            category=str(s["category"]),
            label=str(s.get("label", "")),
        )
        for s in plan["segments"]
    ]


def atempo_filter_chain(speed: float) -> str:
    """Build a valid ffmpeg ``atempo`` filter chain for any ``speed >= 0.5``."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    if abs(speed - 1.0) < 1e-4:
        return "anull"
    parts: list[str] = []
    rem = float(speed)
    while rem > 2.0 + 1e-6:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5 - 1e-6:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.6f}")
    return ",".join(parts)


def stretch_pcm_s16le(
    pcm_bytes: bytes,
    *,
    speed: float,
    sample_rate: int,
    target_samples: int,
    channels: int = 2,
) -> bytes:
    """Pitch-preserved time-stretch of raw stereo s16le PCM to exact ``target_samples``."""
    frame_bytes = channels * 2
    target_bytes = max(0, target_samples) * frame_bytes
    if target_bytes == 0:
        return b""
    if not pcm_bytes:
        return b"\x00" * target_bytes

    if abs(speed - 1.0) < 1e-4:
        out = pcm_bytes
    else:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required for audio time-stretching")
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                str(channels),
                "-i",
                "pipe:0",
                "-af",
                atempo_filter_chain(speed),
                "-f",
                "s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                str(channels),
                "pipe:1",
            ],
            input=pcm_bytes,
            capture_output=True,
            check=True,
        )
        out = proc.stdout

    # Enforce exact sample count so cumulative A/V drift across 10 hours is 0.
    if len(out) > target_bytes:
        return out[:target_bytes]
    if len(out) < target_bytes:
        pad = target_bytes - len(out)
        # Repeat last stereo sample (or silence) to avoid pops
        tail = out[-frame_bytes:] if len(out) >= frame_bytes else b"\x00" * frame_bytes
        return out + tail * (pad // frame_bytes)
    return out


_BADGE_CACHE: dict[str, np.ndarray] = {}


def stamp_speed_badge(frame: np.ndarray, speed: float, *, layout: str = "youtube") -> np.ndarray:
    """Overlay a clean speed indicator pill (e.g. ``2.0x``) when ``speed > 1.01``."""
    if speed <= 1.01:
        return frame
    label = f"{speed:.2f}x".rstrip("0").rstrip(".") + ("x" if not f"{speed:.2f}".rstrip("0").endswith("x") else "")
    # Normalize cleanly: e.g. 2.0 -> "2x", 1.25 -> "1.25x"
    num = f"{speed:.2f}".rstrip("0").rstrip(".")
    label = f"{num}x"
    patch = _BADGE_CACHE.get(label)
    if patch is None:
        w, h = 76, 20
        img = Image.new("RGB", (w, h), (18, 22, 32))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=6, fill=(44, 34, 16), outline=(255, 196, 86))
        font = ImageFont.load_default(size=12)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((w - tw) // 2, (h - th) // 2 - 1), label, fill=(255, 214, 102), font=font)
        patch = np.asarray(img, dtype=np.uint8)
        _BADGE_CACHE[label] = patch

    out = frame.copy()
    ph, pw = patch.shape[:2]
    if layout == "youtube" and out.shape[1] >= 480 and out.shape[0] >= 120:
        # Top-right corner inside the TIMER panel header, strictly above the clock patch.
        x0 = 480 - 15 - pw - 10
        y0 = 15 + 3
    else:
        x0 = max(4, out.shape[1] - pw - 6)
        y0 = 4
    if y0 + ph <= out.shape[0] and x0 + pw <= out.shape[1]:
        out[y0 : y0 + ph, x0 : x0 + pw] = patch
    return out


def print_plan_summary(plan: dict[str, Any]) -> None:
    fps = float(plan.get("fps", 60.0))
    emu_f = int(plan["emulated_frames"])
    out_f = int(plan["output_frames"])
    emu_h = float(plan.get("emulated_hours", emu_f / fps / 3600.0))
    out_h = float(plan.get("output_hours", out_f / fps / 3600.0))
    final_timer = plan.get("final_timer") or format_clock_hms(emu_f, fps)
    out_timer = plan.get("output_timer") or format_clock_hms(out_f, fps)
    sub_10h = bool(plan.get("sub_10h", out_h < 10.0))
    print(f"Mode:             {plan.get('mode', 'speedup')}")
    print(
        f"Emulated run:     {emu_f:,d} frames  "
        f"({final_timer} / {emu_h:.2f}h @ {fps:.0f}fps)"
    )
    print(
        f"Planned video:    {out_f:,d} frames  "
        f"({out_timer} / {out_h:.2f}h @ {fps:.0f}fps)  "
        f"sub_10h={sub_10h}"
    )
    print(f"Segments:         {len(plan.get('segments') or [])}")
    cat_summary = plan.get("category_summary") or {}
    if cat_summary:
        print("Category breakdown:")
        for cat, stats in cat_summary.items():
            spds = ",".join(f"{s:g}x" for s in stats["speeds"])
            print(
                f"  {cat:14s}: {stats['segments']:4d} segs | "
                f"emu={stats['emu_minutes']:6.1f}m -> out={stats['out_minutes']:6.1f}m | speed={spds}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Recording dir containing report.json (or path to report.json)")
    parser.add_argument("--out", type=Path, help="Where to write speed_plan.json")
    parser.add_argument("--mode", choices=("speedup", "1x"), default="speedup")
    parser.add_argument("--target-hours", type=float, default=9.5)
    parser.add_argument("--boring-fight-speed", type=float, default=2.0)
    parser.add_argument("--grind-fight-speed", type=float, default=2.0)
    parser.add_argument("--transition-speed", type=float, default=1.25)
    parser.add_argument("--story-boss-speed", type=float, default=1.0)
    parser.add_argument("--climax-boss-speed", type=float, default=1.0)
    parser.add_argument("--cutscene-speed", type=float, default=1.0)
    parser.add_argument("--no-auto-fit", action="store_true")
    args = parser.parse_args(argv)

    report_path = args.recording / "report.json" if args.recording.is_dir() else args.recording
    cfg = SpeedConfig(
        target_hours=args.target_hours,
        boring_fight_speed=args.boring_fight_speed,
        grind_fight_speed=args.grind_fight_speed,
        transition_speed=args.transition_speed,
        story_boss_speed=args.story_boss_speed,
        climax_boss_speed=args.climax_boss_speed,
        cutscene_speed=args.cutscene_speed,
        auto_fit=not args.no_auto_fit,
    )
    plan = build_speed_plan(report_path, config=cfg, mode=args.mode)
    print_plan_summary(plan)
    out_path = args.out or (report_path.parent / "speed_plan.json")
    out_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
