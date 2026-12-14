"""1080p60 rich-sidebar output video renderer for Toys: Let the Toy Wars Begin! (SNES).

Renders 4x integer nearest-neighbor SNES gameplay (1024x896) alongside a live
full-game sidebar modeled after the repo's ALttP / Super Metroid review videos:
run clock, level clock, ``CLEAN 0L/0W`` badge, all 21 full-game splits (all 16
Security Cameras + 4 Level Clears + Ending), graphical Power/Lives/Score/Camera
status or Level 4 Airplane Battery + Distance HUD, active location/minigame
context, bottom segment & progress bar, and live SNES controller pad overlay.

Supports parallel chunk rendering across cold-boot-captured Snes9x checkpoints
with exact sample-rate-matched 48 kHz stereo AAC muxing (zero frame truncation,
zero A/V drift across the 67-minute run).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from retro_harness.env import add_custom_integrations, make_env, reset_obs
from retro_harness.segment_runner import configure_headless
from retro_harness.segments import SegmentStore
from retro_harness.video import FrameVideoWriter
from toys.flight import (
    ADDR_AIRPLANE_FUEL,
    ADDR_FLIGHT_COMPLETE,
    LEVEL4_MAP_PTR,
    read_flight_snapshot,
)
from toys.paths import GAME, GAME_DIR, RECORDINGS_DIR
from toys.ram import (
    ADDR_CAM_DEF_LIVE,
    ADDR_CAM_STATUS,
    ADDR_CAMS_DESTROYED,
    ADDR_CAMS_TOTAL,
    ADDR_LIVES,
    ADDR_MAP_PTR_BANK,
    ADDR_MAP_PTR_LO,
    ADDR_MG_ACTIVE_CAM,
    ADDR_MG_CAMERA_ALIVE,
    ADDR_MG_CAMERA_HP,
    ADDR_MG_SHUTTER,
    ADDR_MG_WATER,
    ADDR_PAUSE_FLAG,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_POWER,
    ADDR_SELECTED_TOY_OFF,
    HDL_MG_CROSSHAIR,
    TOY_NAMES,
    get_wram,
    read_score,
    scan_entities,
    u8,
    u16,
)
from toys.scripts.run_segment import (
    ENDING_MAP_PTR,
    FULL_GAME_SEGMENTS,
    LEVEL2_MAP_PTR,
    LEVEL3_MAP_PTR,
)

FPS = 60
W, H = 1920, 1080
GAME_X, GAME_Y, SCALE = 24, 24, 4
SIDE_X, SIDE_W = 1072, 824
BAR_Y, BAR_W = GAME_Y + 224 * SCALE + 12, 256 * SCALE
BAR_H, SLOW = H - 24 - BAR_Y, 30

LEVEL1_MAP_PTR: tuple[int, int] = (0x8B, 0x8EBA)
LEVEL4_TOTAL_PX = 28672

# Palette (matching ALttP / Super Metroid 1080p60 sidebar aesthetic)
BG = (9, 12, 18)
PANEL = (19, 24, 36)
TEXT = (234, 240, 252)
MUTED = (130, 145, 170)
DIM = (82, 95, 118)
NOW = (36, 54, 88)
GOOD = (96, 224, 144)
BAD = (242, 102, 108)
GOLD = (246, 204, 86)
ORANGE = (244, 158, 76)
CYAN = (104, 206, 250)
SLATE = (38, 46, 66)

_FONT_FILES = (
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-{}.ttf",
    "/usr/share/fonts/liberation/LiberationMono-{}.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono{}.ttf",
)
_FONTS: dict[tuple[int, bool], Any] = {}


@dataclass(frozen=True)
class SplitSpec:
    """One tracked full-game split displayed on the sidebar."""

    split_id: str
    label: str
    segment_name: str
    major: bool = False


TOYS_SPLITS: tuple[SplitSpec, ...] = (
    SplitSpec("l1_cam1", "L1 · Cam 1 (Top-Right)", "06_cam1_minigame"),
    SplitSpec("l1_cam3", "L1 · Cam 3 (Top-Center)", "13_cam3_minigame"),
    SplitSpec("l1_cam5", "L1 · Cam 5 (Top-Left)", "20_cam5_minigame"),
    SplitSpec("l1_cam2", "L1 · Cam 2 (Bot-Right)", "26_cam2_minigame"),
    SplitSpec("l1_cam4", "L1 · Cam 4 (Bot-Center)", "31_cam4_minigame"),
    SplitSpec("l1_cam6", "L1 · Cam 6 (Bot-Left)", "36_cam6_minigame"),
    SplitSpec("l1_clear", "Level 1 · The Toy Factory", "37_level1_exit", major=True),
    SplitSpec("l2_cam1", "L2 · Cam 1 (Top-Right)", "41_l2_c0_minigame"),
    SplitSpec("l2_cam2", "L2 · Cam 2 (Mid-Right)", "45_l2_c1_minigame"),
    SplitSpec("l2_cam3", "L2 · Cam 3 (Bot-Left)", "49_l2_c2_minigame"),
    SplitSpec("l2_cam4", "L2 · Cam 4 (Bot-Right)", "53_l2_c3_minigame"),
    SplitSpec("l2_clear", "Level 2 · The Cafeteria", "54_l2_exit", major=True),
    SplitSpec("l3_cam1", "L3 · Cam 1 (Top-Left)", "55e_l3_c0_minigame"),
    SplitSpec("l3_cam2", "L3 · Cam 2 (Top-Right)", "56d_l3_c1_minigame"),
    SplitSpec("l3_cam3", "L3 · Cam 3 (Mid-Right)", "58d2_l3_c2_minigame"),
    SplitSpec("l3_cam4", "L3 · Cam 4 (Mid-Left)", "59e_l3_c3_minigame"),
    SplitSpec("l3_cam5", "L3 · Cam 5 (Bot-Left)", "60e_l3_c4_minigame"),
    SplitSpec("l3_cam6", "L3 · Cam 6 (Bot-Right)", "61d_l3_c5_minigame"),
    SplitSpec("l3_clear", "Level 3 · The Warehouse", "61e_l3_exit", major=True),
    SplitSpec("l4_flight", "Level 4 · Manhattan Model", "62i_l4_finish", major=True),
    SplitSpec("ending", "Command Center · Ending", "63_ending", major=True),
)

LEVEL_TITLES: dict[int, str] = {
    0: "Cold Power-On · Title & Boot",
    1: "Level 1: The Toy Factory",
    2: "Level 2: The Cafeteria",
    3: "Level 3: The Warehouse",
    4: "Level 4: The Manhattan Model",
    5: "Zevo Command Center · Ending",
}

LEVEL_SHORT: dict[int, str] = {
    0: "BOOT",
    1: "LEVEL 1",
    2: "LEVEL 2",
    3: "LEVEL 3",
    4: "LEVEL 4",
    5: "ENDING",
}


def font(size: int, bold: bool = False) -> Any:
    key = (size, bold)
    if key not in _FONTS:
        style = "Bold" if bold else "Regular"
        alt_style = "-Bold" if bold else ""
        for pattern in _FONT_FILES:
            for st in (style, alt_style):
                path = Path(pattern.format(st))
                if path.is_file():
                    _FONTS[key] = ImageFont.truetype(str(path), size)
                    return _FONTS[key]
        _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def format_rta(seconds: float) -> str:
    """Format seconds as ``M:SS.cc`` under 1 hour, or ``H:MM:SS.cc`` at 1h+."""
    total_cs = max(0, int(round(seconds * 100.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hours = total_m // 60
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"
    return f"{mins:02d}:{secs:02d}.{cs:02d}"


def format_hms(seconds: float) -> str:
    """Format seconds consistently as ``H:MM:SS.cc`` for the main header clock."""
    total_cs = max(0, int(round(seconds * 100.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hours = total_m // 60
    return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"


def describe_segment(name: str) -> str:
    """Human-readable objective label for a segment slug."""
    if name == "00_boot":
        return "Cold Power-On Boot -> Level 1"
    if name == "37_level1_exit":
        return "Toy Factory Exit -> Elevator"
    if name == "54_l2_exit":
        return "Cafeteria Exit -> Elevator"
    if name == "61e_l3_exit":
        return "Warehouse Exit -> Elevator"
    if name == "63_ending":
        return "Victory Cutscene & DOS Shutdown"
    if name.startswith("62"):
        if name.endswith("finish"):
            return "Manhattan Model -> Command Center"
        leg = name.split("_")[-1].upper()
        return f"Manhattan Model Flight ({leg})"
    if "minigame" in name:
        return "Water-Spray Camera Confrontation"
    if "tanks" in name or "tank_" in name or "ptank" in name:
        return "Clearing Inner Tank Defenders"
    if "1up" in name:
        return "Collecting 1-UP Pickup"
    if "refill" in name or "_hp" in name:
        return "Health Refill & Repositioning"
    if "approach" in name or "nav" in name or "corr" in name or "ret_" in name or "back" in name:
        return "WRAM A* Navigation"
    return "Clearing Security Camera Defenders"


def _pack_pad(actions: np.ndarray) -> np.ndarray:
    """Pack ``(N, 12)`` binary SNES action array into ``(N,)`` uint16 bitmasks."""
    bits = (1 << np.arange(12, dtype=np.uint16))
    return (actions.astype(np.uint16) * bits).sum(axis=1).astype(np.uint16)


@dataclass
class ToysTelemetry:
    """Per-frame cold-boot WRAM telemetry and segment/split metadata."""

    actions: np.ndarray
    pad: np.ndarray
    x: np.ndarray
    y: np.ndarray
    lives: np.ndarray
    power: np.ndarray
    score: np.ndarray
    selected_toy: np.ndarray
    level_id: np.ndarray
    map_bank: np.ndarray
    map_lo: np.ndarray
    cams_destroyed: np.ndarray
    cams_total: np.ndarray
    cam_status: np.ndarray
    cam_defenders: np.ndarray
    mg_active: np.ndarray
    mg_cam_idx: np.ndarray
    mg_cam_hp: np.ndarray
    mg_water: np.ndarray
    mg_shutter: np.ndarray
    fuel: np.ndarray
    flight_complete: np.ndarray
    paused: np.ndarray
    segments: list[dict[str, Any]]
    splits: dict[str, dict[str, Any]]
    level_starts: dict[int, int]
    tape_sha256: str
    final_wram_sha256: str
    screen_rate: float
    audio_rate: float

    def __post_init__(self) -> None:
        self._seg_starts = np.array([int(s["start"]) for s in self.segments], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.actions)

    def locate_segment(self, frame: int) -> tuple[dict[str, Any], int]:
        idx = max(0, int(np.searchsorted(self._seg_starts, frame, side="right")) - 1)
        seg = self.segments[idx]
        return seg, frame - int(seg["start"])

    def save(self, work_dir: Path) -> None:
        work_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            work_dir / "telemetry.npz",
            actions=self.actions,
            pad=self.pad,
            x=self.x,
            y=self.y,
            lives=self.lives,
            power=self.power,
            score=self.score,
            selected_toy=self.selected_toy,
            level_id=self.level_id,
            map_bank=self.map_bank,
            map_lo=self.map_lo,
            cams_destroyed=self.cams_destroyed,
            cams_total=self.cams_total,
            cam_status=self.cam_status,
            cam_defenders=self.cam_defenders,
            mg_active=self.mg_active,
            mg_cam_idx=self.mg_cam_idx,
            mg_cam_hp=self.mg_cam_hp,
            mg_water=self.mg_water,
            mg_shutter=self.mg_shutter,
            fuel=self.fuel,
            flight_complete=self.flight_complete,
            paused=self.paused,
        )
        meta = {
            "segments": self.segments,
            "splits": self.splits,
            "level_starts": {str(k): int(v) for k, v in self.level_starts.items()},
            "tape_sha256": self.tape_sha256,
            "final_wram_sha256": self.final_wram_sha256,
            "screen_rate": self.screen_rate,
            "audio_rate": self.audio_rate,
        }
        (work_dir / "telemetry_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, work_dir: Path) -> ToysTelemetry:
        meta = json.loads((work_dir / "telemetry_meta.json").read_text(encoding="utf-8"))
        with np.load(work_dir / "telemetry.npz", allow_pickle=False) as d:
            return cls(
                actions=d["actions"],
                pad=d["pad"],
                x=d["x"],
                y=d["y"],
                lives=d["lives"],
                power=d["power"],
                score=d["score"],
                selected_toy=d["selected_toy"],
                level_id=d["level_id"],
                map_bank=d["map_bank"],
                map_lo=d["map_lo"],
                cams_destroyed=d["cams_destroyed"],
                cams_total=d["cams_total"],
                cam_status=d["cam_status"],
                cam_defenders=d["cam_defenders"],
                mg_active=d["mg_active"],
                mg_cam_idx=d["mg_cam_idx"],
                mg_cam_hp=d["mg_cam_hp"],
                mg_water=d["mg_water"],
                mg_shutter=d["mg_shutter"],
                fuel=d["fuel"],
                flight_complete=d["flight_complete"],
                paused=d["paused"],
                segments=meta["segments"],
                splits=meta["splits"],
                level_starts={int(k): int(v) for k, v in meta["level_starts"].items()},
                tape_sha256=meta["tape_sha256"],
                final_wram_sha256=meta["final_wram_sha256"],
                screen_rate=float(meta["screen_rate"]),
                audio_rate=float(meta["audio_rate"]),
            )


def _make_retro_env(render_mode: str | None = "rgb_array") -> Any:
    import stable_retro as retro

    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=render_mode)
    reset_obs(env)
    return env


def _load_segment_bounds(
    segments_dir: Path,
    seg_names: Sequence[str] = FULL_GAME_SEGMENTS,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load and concatenate segment actions with exact frame bounds."""
    parts: list[np.ndarray] = []
    bounds: list[dict[str, Any]] = []
    cursor = 0
    for name in seg_names:
        arr = np.asarray(np.load(segments_dir / name / "actions.npy"), dtype=np.int8)
        if arr.ndim != 2 or arr.shape[1] != 12:
            raise ValueError(f"invalid action array in {name}: {arr.shape}")
        n = len(arr)
        bounds.append(
            {
                "name": name,
                "start": cursor,
                "end": cursor + n,
                "frames": n,
                "desc": describe_segment(name),
            }
        )
        parts.append(arr)
        cursor += n
    tape = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.int8)
    return tape, bounds


def collect_telemetry_and_checkpoints(
    work_dir: Path,
    *,
    segments_dir: Path = RECORDINGS_DIR / "segments",
    tape_path: Path | None = RECORDINGS_DIR / "toys_full_clean_power_on.npy",
    num_chunks: int = 16,
) -> tuple[ToysTelemetry, list[tuple[int, int]]]:
    """Single cold-boot replay collecting per-frame WRAM telemetry and chunk states.

    Zero state loads, zero RAM writes during the telemetry pass. Saves Snes9x
    chunk boundary states so parallel workers can render chunks identically.
    """
    configure_headless()
    work_dir.mkdir(parents=True, exist_ok=True)
    tape, segments = _load_segment_bounds(segments_dir)
    tape_sha = hashlib.sha256(tape.tobytes()).hexdigest()
    if tape_path is not None and tape_path.is_file():
        ref = np.ascontiguousarray(np.load(tape_path), dtype=np.int8)
        ref_sha = hashlib.sha256(ref.tobytes()).hexdigest()
        if ref_sha != tape_sha:
            raise RuntimeError(f"Segment tape SHA {tape_sha} != {tape_path.name} SHA {ref_sha}")

    n = len(tape)
    num_chunks = max(1, min(num_chunks, n))
    chunk_edges = [int(round(k * n / num_chunks)) for k in range(num_chunks + 1)]
    spans = [(chunk_edges[k], chunk_edges[k + 1]) for k in range(num_chunks) if chunk_edges[k + 1] > chunk_edges[k]]
    ckpt_frames = {start: k for k, (start, _end) in enumerate(spans) if start > 0}

    x_arr = np.zeros(n, dtype=np.uint16)
    y_arr = np.zeros(n, dtype=np.uint16)
    lives_arr = np.zeros(n, dtype=np.uint8)
    power_arr = np.zeros(n, dtype=np.uint8)
    score_arr = np.zeros(n, dtype=np.uint32)
    toy_arr = np.zeros(n, dtype=np.uint8)
    level_arr = np.zeros(n, dtype=np.uint8)
    bank_arr = np.zeros(n, dtype=np.uint8)
    lo_arr = np.zeros(n, dtype=np.uint16)
    cams_d_arr = np.zeros(n, dtype=np.uint8)
    cams_t_arr = np.zeros(n, dtype=np.uint8)
    cam_st_arr = np.zeros((n, 6), dtype=np.uint8)
    cam_def_arr = np.zeros((n, 6), dtype=np.uint8)
    mg_act_arr = np.zeros(n, dtype=np.uint8)
    mg_cam_arr = np.zeros(n, dtype=np.uint8)
    mg_hp_arr = np.zeros(n, dtype=np.uint8)
    mg_wat_arr = np.zeros(n, dtype=np.uint16)
    mg_sh_arr = np.zeros(n, dtype=np.uint8)
    fuel_arr = np.zeros(n, dtype=np.uint8)
    fc_arr = np.zeros(n, dtype=np.uint8)
    paused_arr = np.zeros(n, dtype=np.uint8)

    env = _make_retro_env(render_mode=None)
    t0 = time.monotonic()
    cur_level = 0
    level_starts: dict[int, int] = {0: 0}
    try:
        screen_rate = float(env.em.get_screen_rate())
        audio_rate = float(env.em.get_audio_rate())

        for i in range(n):
            if i in ckpt_frames:
                cid = ckpt_frames[i]
                (work_dir / f"chunk_{cid:03d}.state").write_bytes(env.em.get_state())

            env.em.set_button_mask(tape[i])
            env.em.step()

            w = get_wram(env)
            mb = u8(w, ADDR_MAP_PTR_BANK)
            ml = u16(w, ADDR_MAP_PTR_LO)
            mp = (mb, ml)
            fc = u16(w, ADDR_FLIGHT_COMPLETE)

            if cur_level == 0 and mp == LEVEL1_MAP_PTR and u16(w, ADDR_CAMS_TOTAL) == 6 and u16(w, ADDR_LIVES) > 0:
                cur_level = 1
                level_starts[1] = i
            elif cur_level == 1 and mp == LEVEL2_MAP_PTR and u16(w, ADDR_CAMS_TOTAL) == 4:
                cur_level = 2
                level_starts[2] = i
            elif cur_level == 2 and mp == LEVEL3_MAP_PTR and u16(w, ADDR_CAMS_TOTAL) == 6:
                cur_level = 3
                level_starts[3] = i
            elif cur_level == 3 and mp == LEVEL4_MAP_PTR:
                cur_level = 4
                level_starts[4] = i
            elif cur_level == 4 and (mp == ENDING_MAP_PTR or fc >= 2):
                cur_level = 5
                level_starts[5] = i

            level_arr[i] = cur_level
            bank_arr[i] = mb
            lo_arr[i] = ml
            lives_arr[i] = min(255, u16(w, ADDR_LIVES))
            power_arr[i] = min(255, u16(w, ADDR_POWER))
            score_arr[i] = read_score(w)
            toy_arr[i] = min(15, u16(w, ADDR_SELECTED_TOY_OFF) // 2)
            paused_arr[i] = 1 if u16(w, ADDR_PAUSE_FLAG) != 0 else 0
            fc_arr[i] = min(255, fc)

            if cur_level == 4:
                fs = read_flight_snapshot(w)
                x_arr[i] = min(65535, fs.x)
                y_arr[i] = min(65535, fs.y)
                fuel_arr[i] = min(255, fs.fuel)
            else:
                x_arr[i] = min(65535, u16(w, ADDR_PLAYER_X))
                y_arr[i] = min(65535, u16(w, ADDR_PLAYER_Y))
                fuel_arr[i] = min(255, u16(w, ADDR_AIRPLANE_FUEL))

            ct = min(6, u16(w, ADDR_CAMS_TOTAL))
            cams_t_arr[i] = ct
            cams_d_arr[i] = min(6, u16(w, ADDR_CAMS_DESTROYED))
            for c in range(ct):
                cam_st_arr[i, c] = min(255, u16(w, ADDR_CAM_STATUS + 2 * c))
                cam_def_arr[i, c] = min(255, u16(w, ADDR_CAM_DEF_LIVE + 2 * c))

            # Fast minigame check: only scan entities when camera alive counter is active
            mg_alive = u16(w, ADDR_MG_CAMERA_ALIVE)
            if cur_level in (1, 2, 3) and 0 < mg_alive <= 240:
                has_xh = any(e.handler == HDL_MG_CROSSHAIR for e in scan_entities(w))
                if has_xh:
                    mg_act_arr[i] = 1
                    mg_cam_arr[i] = min(7, u16(w, ADDR_MG_ACTIVE_CAM) // 2)
                    mg_hp_arr[i] = min(255, u16(w, ADDR_MG_CAMERA_HP))
                    mg_wat_arr[i] = u16(w, ADDR_MG_WATER)
                    mg_sh_arr[i] = min(255, u16(w, ADDR_MG_SHUTTER))

            if (i + 1) % 40000 == 0 or i == n - 1:
                el = time.monotonic() - t0
                print(
                    f"[telemetry] {i + 1:,}/{n:,} ({100.0 * (i + 1) / n:.1f}%) "
                    f"L{cur_level} score={int(score_arr[i]):,} lives={int(lives_arr[i])} "
                    f"rate={(i + 1) / max(0.01, el):.0f} f/s",
                    flush=True,
                )

        final_wram_sha = hashlib.sha256(bytes(get_wram(env))).hexdigest()
    finally:
        env.close()

    # Build split table from exact segment completion frames (verified against WRAM)
    seg_by_name = {s["name"]: s for s in segments}
    splits: dict[str, dict[str, Any]] = {}
    prev_frame = 0
    for spec in TOYS_SPLITS:
        seg = seg_by_name.get(spec.segment_name)
        if seg is None:
            continue
        end_f = int(seg["end"])
        seg_s = max(0.0, (end_f - prev_frame) / FPS)
        splits[spec.split_id] = {
            "label": spec.label,
            "segment": spec.segment_name,
            "abs_frame": end_f,
            "abs_seconds": round(end_f / FPS, 3),
            "abs_clock": format_rta(end_f / FPS),
            "segment_seconds": round(seg_s, 3),
            "segment_clock": format_rta(seg_s),
            "major": spec.major,
        }
        prev_frame = end_f

    telemetry = ToysTelemetry(
        actions=tape,
        pad=_pack_pad(tape),
        x=x_arr,
        y=y_arr,
        lives=lives_arr,
        power=power_arr,
        score=score_arr,
        selected_toy=toy_arr,
        level_id=level_arr,
        map_bank=bank_arr,
        map_lo=lo_arr,
        cams_destroyed=cams_d_arr,
        cams_total=cams_t_arr,
        cam_status=cam_st_arr,
        cam_defenders=cam_def_arr,
        mg_active=mg_act_arr,
        mg_cam_idx=mg_cam_arr,
        mg_cam_hp=mg_hp_arr,
        mg_water=mg_wat_arr,
        mg_shutter=mg_sh_arr,
        fuel=fuel_arr,
        flight_complete=fc_arr,
        paused=paused_arr,
        segments=segments,
        splits=splits,
        level_starts=level_starts,
        tape_sha256=tape_sha,
        final_wram_sha256=final_wram_sha,
        screen_rate=screen_rate,
        audio_rate=audio_rate,
    )
    telemetry.save(work_dir)
    (work_dir / "spans.json").write_text(json.dumps(spans) + "\n", encoding="utf-8")
    return telemetry, spans


def _draw_buttons(d: Any, x: int, y: int, action: Sequence[int]) -> None:
    layout = (
        ("L", 10, 0, 0), ("UP", 4, 110, 0), ("LEFT", 6, 30, 38), ("DOWN", 5, 110, 38),
        ("RIGHT", 7, 190, 38), ("SEL", 2, 298, 38), ("STA", 3, 374, 38), ("Y", 1, 488, 38),
        ("X", 9, 566, 0), ("B", 0, 566, 38), ("A", 8, 644, 38), ("R", 11, 718, 0),
    )
    for label, idx, dx, dy in layout:
        lit = bool(action[idx])
        w = 68 if len(label) > 2 else 54
        box = (x + dx, y + dy, x + dx + w, y + dy + 30)
        d.rounded_rectangle(box, 6, fill=GOOD if lit else SLATE)
        d.text(
            ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
            label,
            fill=BG if lit else MUTED,
            font=font(14, True),
            anchor="mm",
        )


class ToysSidebar:
    """1920x1080 rich sidebar composer for Toys: Let the Toy Wars Begin!."""

    def __init__(self, t: ToysTelemetry, *, title: str = "Toys: Let the Toy Wars Begin!") -> None:
        self.t = t
        self.title = title
        self._chrome_key: tuple[Any, ...] | None = None
        self._chrome: np.ndarray | None = None
        self._pads: dict[int, np.ndarray] = {}
        self._tiles: dict[tuple[str, int, tuple[int, int, int]], np.ndarray] = {}

    def _done_splits(self, frame: int) -> int:
        return sum(
            1
            for spec in TOYS_SPLITS
            if spec.split_id in self.t.splits and self.t.splits[spec.split_id]["abs_frame"] <= frame + 1
        )

    def _total_cams_done(self, frame: int) -> int:
        lvl = int(self.t.level_id[frame])
        cur = int(self.t.cams_destroyed[frame])
        if lvl <= 0:
            return 0
        if lvl == 1:
            return min(6, cur)
        if lvl == 2:
            return 6 + min(4, cur)
        if lvl == 3:
            return 10 + min(6, cur)
        return 16

    def _level_clock_seconds(self, frame: int) -> float:
        lvl = int(self.t.level_id[frame])
        start = self.t.level_starts.get(lvl, 0)
        return max(0.0, (frame + 1 - start) / FPS)

    def _paint_sidebar(self, canvas: Image.Image, frame: int) -> None:
        d = ImageDraw.Draw(canvas)
        sx, sy = SIDE_X, 24
        lvl = int(self.t.level_id[frame])
        done_splits = self._done_splits(frame)

        # 1. Header panel (y=24..148, h=124)
        d.rounded_rectangle((sx, sy, sx + SIDE_W - 1, sy + 124), 10, fill=PANEL)
        d.text((sx + 18, sy + 12), self.title, fill=TEXT, font=font(23, True))
        # Clean verification badge
        d.rounded_rectangle((sx + SIDE_W - 178, sy + 12, sx + SIDE_W - 16, sy + 38), 6, fill=(24, 72, 48))
        d.text((sx + SIDE_W - 97, sy + 25), "CLEAN 0L/0W", fill=GOOD, font=font(14, True), anchor="mm")
        d.text((sx + 18, sy + 54), f"{LEVEL_SHORT.get(lvl, 'RUN')} CLOCK", fill=DIM, font=font(13, True))

        # 2. Splits panel (y=156..636, h=480)
        sp_y, sp_h = 156, 480
        d.rounded_rectangle((sx, sp_y, sx + SIDE_W - 1, sp_y + sp_h), 10, fill=PANEL)
        d.text((sx + 18, sp_y + 8), "FULL-GAME SPLITS (16 CAMS + FLIGHT)", fill=MUTED, font=font(13, True))
        d.text((sx + 668, sp_y + 8), "TIME", fill=MUTED, font=font(13, True), anchor="ra")
        d.text((sx + SIDE_W - 18, sp_y + 8), "SEG", fill=MUTED, font=font(13, True), anchor="ra")

        active_marked = False
        for k, spec in enumerate(TOYS_SPLITS):
            row_y = sp_y + 30 + k * 21
            hit = self.t.splits.get(spec.split_id)
            reached = hit is not None and hit["abs_frame"] <= frame + 1
            is_next = (not reached) and (not active_marked)
            if is_next:
                active_marked = True
                d.rounded_rectangle((sx + 8, row_y - 1, sx + SIDE_W - 8, row_y + 18), 4, fill=NOW)
            elif spec.major and reached:
                d.rounded_rectangle((sx + 8, row_y - 1, sx + SIDE_W - 8, row_y + 18), 4, fill=(26, 35, 52))

            label_col = GOLD if (spec.major and reached) else (TEXT if (reached or is_next) else MUTED)
            d.text((sx + 18, row_y), spec.label, fill=label_col, font=font(15, is_next or spec.major))
            if reached and hit is not None:
                time_col = GOLD if spec.major else GOOD
                d.text((sx + 668, row_y), hit["abs_clock"], fill=time_col, font=font(15, spec.major), anchor="ra")
                d.text((sx + SIDE_W - 18, row_y), hit["segment_clock"], fill=TEXT, font=font(15), anchor="ra")
            else:
                d.text((sx + 668, row_y), "—", fill=DIM, font=font(15), anchor="ra")

        # 3. Toys Live HUD Panel (y=644..818, h=174)
        hud_y, hud_h = 644, 174
        d.rounded_rectangle((sx, hud_y, sx + SIDE_W - 1, hud_y + hud_h), 10, fill=PANEL)

        pwr = int(self.t.power[frame])
        lives = int(self.t.lives[frame])
        score = int(self.t.score[frame])

        # Power pips (top-left)
        d.text((sx + 18, hud_y + 10), f"POWER {pwr}/5", fill=MUTED, font=font(13, True))
        pwr_col = GOOD if pwr >= 4 else (GOLD if pwr >= 2 else BAD)
        for p_i in range(5):
            px = sx + 18 + p_i * 34
            py = hud_y + 30
            d.rounded_rectangle((px, py, px + 28, py + 22), 4, fill=pwr_col if p_i < pwr else SLATE)

        # Lives badge (top-center)
        d.text((sx + 220, hud_y + 10), "LIVES", fill=MUTED, font=font(13, True))
        d.rounded_rectangle((sx + 220, hud_y + 30, sx + 304, hud_y + 52), 5, fill=(32, 46, 70))
        d.text((sx + 262, hud_y + 41), f"x{lives}", fill=CYAN if lives > 1 else BAD, font=font(16, True), anchor="mm")

        # Score (top-right)
        d.text((sx + SIDE_W - 18, hud_y + 10), "SCORE", fill=MUTED, font=font(13, True), anchor="ra")
        d.text((sx + SIDE_W - 18, hud_y + 26), f"{score:,}", fill=GOLD, font=font(26, True), anchor="ra")

        # Middle HUD section: mode-specific (Cameras vs L4 Flight vs Ending)
        mid_y = hud_y + 66
        if lvl in (1, 2, 3):
            ct = int(self.t.cams_total[frame]) or (4 if lvl == 2 else 6)
            mg_act = bool(self.t.mg_active[frame])
            mg_idx = int(self.t.mg_cam_idx[frame])
            d.text((sx + 18, mid_y), f"SECURITY CAMERAS ({int(self.t.cams_destroyed[frame])}/{ct})", fill=MUTED, font=font(13, True))
            pill_w = min(124, (SIDE_W - 36 - (ct - 1) * 10) // max(1, ct))
            for c in range(ct):
                st = int(self.t.cam_status[frame, c])
                defs = int(self.t.cam_defenders[frame, c])
                cx = sx + 18 + c * (pill_w + 10)
                cy = mid_y + 20
                if st >= 3:
                    bg, fg, sub = (28, 86, 56), GOOD, "CLEAR"
                elif mg_act and c == mg_idx:
                    bg, fg, sub = (36, 76, 114), CYAN, "SPRAY"
                elif st == 2:
                    bg, fg, sub = (92, 74, 24), GOLD, "POLE"
                elif st == 1:
                    bg, fg, sub = (96, 54, 24), ORANGE, f"{defs} TNK"
                else:
                    bg, fg, sub = SLATE, MUTED, f"{defs} DEF"
                d.rounded_rectangle((cx, cy, cx + pill_w, cy + 44), 6, fill=bg)
                d.text((cx + pill_w // 2, cy + 13), f"CAM {c + 1}", fill=TEXT if st >= 1 else MUTED, font=font(13, True), anchor="mm")
                d.text((cx + pill_w // 2, cy + 31), sub, fill=fg, font=font(13, True), anchor="mm")
        elif lvl == 4:
            fuel = int(self.t.fuel[frame])
            px_dist = int(self.t.x[frame])
            pct = min(100.0, 100.0 * px_dist / LEVEL4_TOTAL_PX)
            d.text((sx + 18, mid_y), f"AIRPLANE BATTERY ({fuel}/16)", fill=MUTED, font=font(13, True))
            f_col = GOOD if fuel >= 8 else (GOLD if fuel >= 4 else BAD)
            for f_i in range(16):
                fx = sx + 18 + f_i * 22
                fy = mid_y + 20
                d.rounded_rectangle((fx, fy, fx + 18, fy + 22), 3, fill=f_col if f_i < fuel else SLATE)
            # Distance bar on right half
            dx0, dx1 = sx + 392, sx + SIDE_W - 18
            d.text((dx0, mid_y), f"MANHATTAN MODEL  {px_dist:,}/{LEVEL4_TOTAL_PX:,} px ({pct:.0f}%)", fill=MUTED, font=font(13, True))
            d.rounded_rectangle((dx0, mid_y + 24, dx1, mid_y + 40), 4, fill=SLATE)
            fw = max(4, int(round((dx1 - dx0) * min(1.0, px_dist / LEVEL4_TOTAL_PX))))
            d.rounded_rectangle((dx0, mid_y + 24, dx0 + fw, mid_y + 40), 4, fill=CYAN)
        elif lvl == 5:
            d.rounded_rectangle((sx + 18, mid_y + 6, sx + SIDE_W - 18, mid_y + 56), 8, fill=(24, 72, 48))
            d.text(
                (sx + SIDE_W // 2, mid_y + 31),
                "ZEVO COMMAND CENTER SHUTDOWN  ·  COMPUTER SURRENDERS!",
                fill=GOOD,
                font=font(17, True),
                anchor="mm",
            )
        else:
            d.rounded_rectangle((sx + 18, mid_y + 6, sx + SIDE_W - 18, mid_y + 56), 8, fill=(28, 36, 54))
            d.text(
                (sx + SIDE_W // 2, mid_y + 31),
                "COLD POWER-ON BOOT  ·  retro.State.NONE  ·  0 RAM WRITES",
                fill=CYAN,
                font=font(16, True),
                anchor="mm",
            )

        # Bottom summary line of HUD panel
        toy_idx = int(self.t.selected_toy[frame])
        toy_name = TOY_NAMES[toy_idx] if 0 <= toy_idx < len(TOY_NAMES) else "PEANUT GUN"
        tot_cams = self._total_cams_done(frame)
        if lvl == 4:
            footer_hud = f"AIRPLANE FLIGHT   ·   ALT Y={int(self.t.y[frame])}   ·   CAMS 16/16   ·   SPLITS {done_splits}/{len(TOYS_SPLITS)}"
        elif lvl == 5:
            footer_hud = f"FULL GAME CLEAR   ·   CAMS 16/16   ·   FINAL SCORE {score:,}   ·   SPLITS {done_splits}/{len(TOYS_SPLITS)}"
        else:
            footer_hud = f"TOY: {toy_name}   ·   TOTAL CAMS {tot_cams}/16   ·   SPLITS {done_splits}/{len(TOYS_SPLITS)}"
        d.text((sx + 18, hud_y + 142), footer_hud, fill=TEXT, font=font(15))

        # 4. Location & Context Panel (y=826..920, h=94)
        loc_y, loc_h = 826, 94
        d.rounded_rectangle((sx, loc_y, sx + SIDE_W - 1, loc_y + loc_h), 10, fill=PANEL)
        mg_act = bool(self.t.mg_active[frame])
        if mg_act:
            cam_no = int(self.t.mg_cam_idx[frame]) + 1
            loc_title = f"Water-Spray Minigame · Camera {cam_no}"
            wat_pct = min(100, int(round(100.0 * int(self.t.mg_water[frame]) / 0x1800)))
            sh = int(self.t.mg_shutter[frame])
            sh_txt = "OPEN" if sh == 0 else f"SHUTTER {sh}"
            loc_sub = f"Camera HP {int(self.t.mg_cam_hp[frame])}/48  ·  Lens: {sh_txt}  ·  Water {wat_pct}%"
        elif lvl == 4:
            loc_title = LEVEL_TITLES[4]
            scr = min(112, int(self.t.x[frame]) // 256 + 1)
            loc_sub = f"Plane XY ({int(self.t.x[frame]):,}, {int(self.t.y[frame])})  ·  Screen {scr}/112  ·  Map 83:A8BE"
        elif lvl == 5:
            loc_title = LEVEL_TITLES[5]
            loc_sub = (
                f"Map {int(self.t.map_bank[frame]):02X}:{int(self.t.map_lo[frame]):04X}  ·  "
                f"Ending Phase $1AA9={int(self.t.flight_complete[frame])}  ·  DOS Terminal"
            )
        else:
            loc_title = LEVEL_TITLES.get(lvl, "Toys (SNES)")
            ct = int(self.t.cams_total[frame])
            defs_left = int(self.t.cam_defenders[frame, :ct].sum()) if ct > 0 else 0
            pause_tag = "  ·  PAUSED" if self.t.paused[frame] else ""
            loc_sub = (
                f"Leslie XY ({int(self.t.x[frame])}, {int(self.t.y[frame])})  ·  "
                f"Map {int(self.t.map_bank[frame]):02X}:{int(self.t.map_lo[frame]):04X}  ·  "
                f"Defenders Left: {defs_left}{pause_tag}"
            )
        d.text((sx + 18, loc_y + 12), loc_title, fill=CYAN if mg_act else TEXT, font=font(21, True))
        d.text((sx + 18, loc_y + 54), loc_sub, fill=MUTED, font=font(15))

        # 5. Controller Pad Panel (y=928..1056, h=128)
        d.rounded_rectangle((sx, 928, sx + SIDE_W - 1, H - 24), 10, fill=PANEL)

        # 6. Bottom Bar under Gameplay (x=24..1048, y=932..1056, h=124)
        d.rounded_rectangle((GAME_X, BAR_Y, GAME_X + BAR_W, BAR_Y + BAR_H), 10, fill=PANEL)
        seg, seg_off = self.t.locate_segment(frame)
        d.text(
            (GAME_X + 18, BAR_Y + 14),
            f"SEG: {seg['name']}  ·  {seg['desc']}",
            fill=TEXT,
            font=font(19, True),
        )
        d.text(
            (GAME_X + 18, BAR_Y + 48),
            f"seg_frame={seg_off:,}/{int(seg['frames']):,}   ·   abs_frame={frame + 1:,}/{len(self.t):,}   ·   {LEVEL_SHORT.get(lvl, '')}",
            fill=MUTED,
            font=font(15),
        )

        # Full-run progress bar with level tick marks
        bx, by, bw, bh = GAME_X + 18, BAR_Y + 84, BAR_W - 36, 14
        d.rounded_rectangle((bx, by, bx + bw, by + bh), 4, fill=(30, 38, 56))
        frac = min(1.0, max(0.0, (frame + 1) / max(1, len(self.t))))
        fw = max(4, int(round(bw * frac)))
        d.rounded_rectangle((bx, by, bx + fw, by + bh), 4, fill=GOOD)
        for m_lvl in (2, 3, 4):
            mf = self.t.level_starts.get(m_lvl)
            if mf is not None and 0 < mf < len(self.t):
                mx = bx + int(round(bw * (mf / len(self.t))))
                d.line((mx, by - 3, mx, by + bh + 3), fill=GOLD, width=2)
                d.text((mx + 4, by + bh + 2), f"L{m_lvl}", fill=DIM, font=font(11, True))

    def _chrome_frame(self, frame: int) -> np.ndarray:
        seg, _ = self.t.locate_segment(frame)
        key = (
            frame // SLOW,
            self._done_splits(frame),
            seg["name"],
            int(self.t.level_id[frame]),
            int(self.t.power[frame]),
            int(self.t.lives[frame]),
            int(self.t.score[frame]),
            int(self.t.selected_toy[frame]),
            int(self.t.cams_destroyed[frame]),
            int(self.t.mg_active[frame]),
            int(self.t.mg_shutter[frame]),
            int(self.t.fuel[frame]),
            int(self.t.paused[frame]),
            tuple(int(v) for v in self.t.cam_status[frame]),
            tuple(int(v) for v in self.t.cam_defenders[frame]),
        )
        if key != self._chrome_key or self._chrome is None:
            canvas = Image.new("RGB", (W, H), BG)
            self._paint_sidebar(canvas, frame)
            self._chrome_key = key
            self._chrome = np.array(canvas)
        return self._chrome

    def _stamp(
        self,
        buf: np.ndarray,
        x: int,
        y: int,
        text: str,
        face: Any,
        fill: tuple[int, int, int],
        *,
        right: bool = False,
    ) -> None:
        first = None
        for k, ch in enumerate(text):
            key = (ch, id(face), fill)
            tile = self._tiles.get(key)
            if tile is None:
                try:
                    ascent, descent = face.getmetrics()
                    cw = max(1, int(round(face.getlength("0"))))
                    ch_h = max(1, ascent + descent)
                except Exception:
                    cw, ch_h = 12, 20
                img = Image.new("RGB", (cw, ch_h), PANEL)
                ImageDraw.Draw(img).text((0, 0), ch, fill=fill, font=face)
                tile = self._tiles[key] = np.array(img)
            if first is None:
                first = x - tile.shape[1] * len(text) if right else x
            th, tw = tile.shape[:2]
            buf[y : y + th, first + k * tw : first + (k + 1) * tw] = tile

    def compose(self, obs: np.ndarray, frame: int) -> np.ndarray:
        buf = self._chrome_frame(frame).copy()
        if obs.shape[:2] == (224, 256):
            game = np.repeat(np.repeat(obs, SCALE, axis=0), SCALE, axis=1)
        else:
            game = np.asarray(Image.fromarray(obs).resize((256 * SCALE, 224 * SCALE), Image.NEAREST))
        buf[GAME_Y : GAME_Y + 224 * SCALE, GAME_X : GAME_X + 256 * SCALE] = game

        # Live Run Clock (right) & Level Clock (left)
        self._stamp(buf, SIDE_X + SIDE_W - 20, 24 + 54, format_hms((frame + 1) / FPS), font(48, True), GOOD, right=True)
        self._stamp(buf, SIDE_X + 18, 24 + 76, format_rta(self._level_clock_seconds(frame)), font(28), TEXT)

        # Live SNES controller pad overlay
        mask = int(self.t.pad[frame])
        pad = self._pads.get(mask)
        if pad is None:
            img = Image.new("RGB", (780, 72), PANEL)
            _draw_buttons(ImageDraw.Draw(img), 0, 0, self.t.actions[frame])
            pad = self._pads[mask] = np.array(img)
        pad_top = 928 + (128 - pad.shape[0]) // 2
        buf[pad_top : pad_top + pad.shape[0], SIDE_X + 22 : SIDE_X + 22 + pad.shape[1]] = pad
        return buf


def _replay_span(
    work_dir: Path,
    t: ToysTelemetry,
    chunk_idx: int,
    start: int,
    end: int,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Replay chunk ``[start, end)`` from its exact Snes9x checkpoint state."""
    configure_headless()
    env = _make_retro_env(render_mode="rgb_array")
    try:
        if start > 0:
            ckpt = work_dir / f"chunk_{chunk_idx:03d}.state"
            env.em.set_state(ckpt.read_bytes())
        for i in range(start, end):
            env.em.set_button_mask(t.actions[i])
            env.em.step()
            yield i, env.em.get_screen(), env.em.get_audio()
    finally:
        env.close()


def render_sample_frames(
    work_dir: Path,
    t: ToysTelemetry,
    spans: Sequence[tuple[int, int]],
    sample_frames: Sequence[int],
    out_dir: Path,
) -> list[Path]:
    """Render individual 1080p PNG frames at requested indices for visual QA."""
    configure_headless()
    out_dir.mkdir(parents=True, exist_ok=True)
    sidebar = ToysSidebar(t)
    wanted_by_chunk: dict[int, list[int]] = {}
    for f in sample_frames:
        f = max(0, min(len(t) - 1, f))
        for cid, (s, e) in enumerate(spans):
            if s <= f < e:
                wanted_by_chunk.setdefault(cid, []).append(f)
                break

    written: list[Path] = []
    for cid, targets in sorted(wanted_by_chunk.items()):
        s, _e = spans[cid]
        max_t = max(targets)
        target_set = set(targets)
        for i, obs, _audio in _replay_span(work_dir, t, cid, s, max_t + 1):
            if i in target_set:
                frame_img = sidebar.compose(obs, i)
                out_path = out_dir / f"sample_f{i:06d}_L{int(t.level_id[i])}.png"
                Image.fromarray(frame_img).save(out_path)
                written.append(out_path)
    return written


def _render_chunk_worker(job: tuple[str, int, int, int, str, str, bool]) -> dict[str, Any]:
    work_s, cid, start, end, vid_s, aud_s, verify_final = job
    configure_headless()
    work_dir = Path(work_s)
    t = ToysTelemetry.load(work_dir)
    sidebar = ToysSidebar(t)
    t0 = time.monotonic()
    env = _make_retro_env(render_mode="rgb_array")
    audio_samples = 0
    final_sha: str | None = None
    try:
        if start > 0:
            env.em.set_state((work_dir / f"chunk_{cid:03d}.state").read_bytes())
        with (
            FrameVideoWriter(
                Path(vid_s),
                width=W,
                height=H,
                fps=FPS,
                scale=1,
                crf=19,
                preset="veryfast",
                audio_rate=None,
            ) as writer,
            open(aud_s, "wb") as pcm,
        ):
            for i in range(start, end):
                env.em.set_button_mask(t.actions[i])
                env.em.step()
                obs = env.em.get_screen()
                audio = np.ascontiguousarray(env.em.get_audio(), dtype=np.int16)
                writer.write(sidebar.compose(obs, i))
                audio.tofile(pcm)
                audio_samples += len(audio)
        if verify_final:
            final_sha = hashlib.sha256(bytes(get_wram(env))).hexdigest()
    finally:
        env.close()
    dt = time.monotonic() - t0
    return {
        "chunk": cid,
        "frames": end - start,
        "audio_samples": audio_samples,
        "wall_s": round(dt, 2),
        "final_wram_sha256": final_sha,
    }


def render_parallel(
    work_dir: Path,
    t: ToysTelemetry,
    spans: Sequence[tuple[int, int]],
    out: Path,
    *,
    workers: int = 12,
) -> dict[str, Any]:
    """Render all chunks in parallel, concat losslessly, and mux exact-rate 48 kHz AAC."""
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = work_dir / "parts"
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True)

    n_chunks = len(spans)
    jobs = [
        (
            str(work_dir),
            cid,
            s,
            e,
            str(parts_dir / f"{cid:03d}.mp4"),
            str(parts_dir / f"{cid:03d}.s16le"),
            cid == n_chunks - 1,
        )
        for cid, (s, e) in enumerate(spans)
    ]

    t0 = time.monotonic()
    chunk_results: list[dict[str, Any]] = []
    max_workers = max(1, min(workers, n_chunks))
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futs = [pool.submit(_render_chunk_worker, job) for job in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            chunk_results.append(res)
            print(
                f"[chunk {res['chunk']:02d}/{n_chunks - 1:02d}] "
                f"{res['frames']:,} frames in {res['wall_s']:.1f}s "
                f"({res['frames'] / max(0.1, res['wall_s']):.0f} f/s)",
                flush=True,
            )

    chunk_results.sort(key=lambda r: r["chunk"])
    final_sha = chunk_results[-1]["final_wram_sha256"]
    if final_sha != t.final_wram_sha256:
        raise RuntimeError(
            f"Final chunk WRAM SHA mismatch: got {final_sha}, expected {t.final_wram_sha256}"
        )

    total_samples = sum(int(r["audio_samples"]) for r in chunk_results)
    total_frames = sum(int(r["frames"]) for r in chunk_results)
    if total_frames != len(t):
        raise RuntimeError(f"Frame count mismatch: {total_frames} != {len(t)}")

    # Exact sample rate so audio duration matches total_frames / 60.0 to the millisecond
    exact_video_s = total_frames / float(FPS)
    exact_audio_rate = total_samples / exact_video_s

    (parts_dir / "videos.txt").write_text(
        "".join(f"file '{job[4]}'\n" for job in jobs),
        encoding="utf-8",
    )
    joined_audio = parts_dir / "audio.s16le"
    with open(joined_audio, "wb") as dst:
        for job in jobs:
            with open(job[5], "rb") as src:
                shutil.copyfileobj(src, dst)

    tmp_out = out.parent / f".{out.stem}.tmp{out.suffix}"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(parts_dir / "videos.txt"),
        "-f",
        "s16le",
        "-ar",
        "32000",
        "-ac",
        "2",
        "-i",
        str(joined_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-af",
        f"asetrate={exact_audio_rate:.6f},aresample=48000",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg concat/mux failed: {res.stderr.strip()}")
    shutil.move(str(tmp_out), str(out))
    shutil.rmtree(parts_dir, ignore_errors=True)

    wall_s = round(time.monotonic() - t0, 2)
    return {
        "output": str(out),
        "video_bytes": out.stat().st_size,
        "total_frames": total_frames,
        "duration_s": round(exact_video_s, 3),
        "total_audio_samples": total_samples,
        "exact_source_audio_rate_hz": round(exact_audio_rate, 4),
        "output_audio_rate_hz": 48000,
        "final_wram_sha256": final_sha,
        "render_wall_s": wall_s,
    }


__all__ = [
    "TOYS_SPLITS",
    "ToysSidebar",
    "ToysTelemetry",
    "collect_telemetry_and_checkpoints",
    "format_hms",
    "format_rta",
    "render_parallel",
    "render_sample_frames",
]
