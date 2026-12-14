"""1080p60 ALttP review video renderer and PNG contact sheets.

Renders 4x nearest-neighbor SNES gameplay alongside a live ALttP split sidebar:
run clock, leg clock, room/screen hex + name, graphical HP hearts, pendant &
crystal indicators, SNES controller pad overlay, and ``CLEAN 0L/0W/0D`` badge.
Supports parallel rendering across per-leg checkpoints via ``ffmpeg`` concat.
"""

from __future__ import annotations

import multiprocessing
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from retro_harness.env import read_state_bytes
from retro_harness.video import FrameVideoWriter, format_snes_buttons
from alttp.review.findings import location_visits
from alttp.review.report import clock, location_name
from alttp.review.telemetry import Telemetry, load as load_telemetry, review_dir
from alttp.splice.assemble import FPS, prepare_power_on_env
from alttp.splice.benchmark import (
    CRYSTAL_ICE_PALACE, CRYSTAL_MISERY_MIRE, CRYSTAL_PALACE_OF_DARKNESS,
    CRYSTAL_SKULL_WOODS, CRYSTAL_SWAMP_PALACE, CRYSTAL_THIEVES_TOWN,
    CRYSTAL_TURTLE_ROCK, NMG_SPLITS, PENDANT_COURAGE, PENDANT_POWER,
    PENDANT_WISDOM, format_rta,
)

W, H = 1920, 1080
GAME_X, GAME_Y, SCALE = 24, 24, 4
SIDE_X, SIDE_W = 1072, 824
BAR_Y, BAR_W = GAME_Y + 224 * SCALE + 12, 256 * SCALE
BAR_H, SLOW = H - 24 - BAR_Y, 30

BG, PANEL, TEXT = (9, 12, 18), (19, 24, 36), (234, 240, 252)
MUTED, DIM, NOW = (130, 145, 170), (82, 95, 118), (36, 54, 88)
GOOD, BAD, GOLD = (96, 224, 144), (242, 102, 108), (246, 204, 86)
HEART_FULL, HEART_EMPTY = (232, 62, 74), (56, 36, 44)
PENDANT_COLS = (
    ("C", PENDANT_COURAGE, (74, 214, 118)),
    ("P", PENDANT_POWER, (78, 158, 248)),
    ("W", PENDANT_WISDOM, (240, 88, 96)),
)
CRYSTAL_ORDER = (
    ("1", CRYSTAL_PALACE_OF_DARKNESS), ("2", CRYSTAL_SWAMP_PALACE),
    ("3", CRYSTAL_SKULL_WOODS), ("4", CRYSTAL_THIEVES_TOWN),
    ("5", CRYSTAL_ICE_PALACE), ("6", CRYSTAL_MISERY_MIRE), ("7", CRYSTAL_TURTLE_ROCK),
)
_FONT_FILES = (
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-{}.ttf",
    "/usr/share/fonts/liberation/LiberationMono-{}.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono{}.ttf",
)
_FONTS: dict[tuple[int, bool], Any] = {}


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


def parse_clock(text: str) -> int:
    """Parse ``M:SS[.cc]`` or ``H:MM:SS`` into a frame count at 60 fps."""
    seconds = 0.0
    for part in text.strip().split(":"):
        seconds = seconds * 60 + float(part)
    return int(round(seconds * FPS))


def clean_badge_text(report: dict[str, Any] | None) -> str:
    proof = (report or {}).get("proof") or {}
    if (
        proof.get("success")
        and proof.get("rom_vanilla", True)
        and proof.get("state_loads", 1) == 0
        and proof.get("ram_writes", 1) == 0
        and proof.get("deaths", 1) == 0
    ):
        return "CLEAN 0L/0W/0D"
    return ""


class Replayer:
    """Emulator replayer that seeks via leg checkpoints and yields ``(i, rgb, audio)``."""

    def __init__(self) -> None:
        self._power_on()

    def _power_on(self) -> None:
        self.env = prepare_power_on_env(render_mode="rgb_array")
        self.fresh = True

    def _seek(self, t: Telemetry, start: int) -> int:
        out_dir = review_dir(t.stem)
        for _s, end, leg in reversed(t.leg_bounds()):
            if end <= start:
                ckpt = out_dir / f"leg_{leg['leg_id']}_leave.state"
                if ckpt.is_file():
                    self.env.em.set_state(read_state_bytes(ckpt))
                    self.fresh = False
                    return end
        if not self.fresh:
            self.env.close()
            self._power_on()
        return 0

    def frames(self, t: Telemetry, start: int, end: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        pos = self._seek(t, start)
        self.fresh = False
        for i in range(pos, min(end, len(t))):
            obs = self.env.step(t.actions[i])[0]
            if i < start:
                continue
            yield i, obs, self.env.em.get_audio()

    def audio_rate(self, fps: int = 60) -> float:
        return self.env.em.get_audio_rate() * fps / self.env.em.get_screen_rate()

    def close(self) -> None:
        self.env.close()


def contact_sheet(
    t: Telemetry,
    start: int,
    end: int,
    out: Path,
    *,
    every: int = 0,
    columns: int = 6,
) -> Path:
    """Render evenly spaced gameplay frames with telemetry labels onto one PNG."""
    start = max(0, start)
    end = min(len(t), end)
    if end <= start:
        raise ValueError(f"empty frame span [{start}, {end})")
    every = every or max(1, (end - start) // 36)
    cells: list[Image.Image] = []
    rep = Replayer()
    try:
        for i, obs, _audio in rep.frames(t, start, end):
            if (i - start) % every != 0:
                continue
            cell = Image.new("RGB", (256, 254), BG)
            cell.paste(Image.fromarray(obs), (0, 0))
            d = ImageDraw.Draw(cell)
            leg, off = t.locate(i)
            loc = f"0x{int(t.room_id[i]):02X}" if t.indoors[i] else f"OW:{int(t.screen_id[i]):02X}"
            d.text(
                (3, 225),
                f"{clock(i)} {loc} HP:{int(t.hp[i])}/{int(t.max_hp[i])}",
                fill=TEXT,
                font=font(11),
            )
            d.text(
                (3, 239),
                f"{leg['leg_id']}+{off} ({int(t.x[i])},{int(t.y[i])}) {format_snes_buttons(t.actions[i])}",
                fill=MUTED,
                font=font(10),
            )
            cells.append(cell)
    finally:
        rep.close()

    rows = max(1, (len(cells) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * 260, rows * 258), (45, 52, 68))
    for k, cell in enumerate(cells):
        sheet.paste(cell, ((k % columns) * 260 + 2, (k // columns) * 258 + 2))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _draw_heart(d: Any, cx: int, cy: int, fill_level: int) -> None:
    """Draw one 16x14 pixel heart: ``fill_level`` in {0=empty, 1=half, 2=full}."""
    pts = [
        (cx, cy + 12), (cx - 7, cy + 5), (cx - 7, cy + 2),
        (cx - 4, cy), (cx, cy + 3), (cx + 4, cy),
        (cx + 7, cy + 2), (cx + 7, cy + 5),
    ]
    d.polygon(pts, fill=HEART_FULL if fill_level == 2 else HEART_EMPTY, outline=(120, 42, 52))
    if fill_level == 1:
        half = [(cx, cy + 12), (cx - 7, cy + 5), (cx - 7, cy + 2), (cx - 4, cy), (cx, cy + 3)]
        d.polygon(half, fill=HEART_FULL)


def _draw_buttons(d: Any, x: int, y: int, action: Sequence[int]) -> None:
    layout = (
        ("L", 10, 0, 0), ("UP", 4, 110, 0), ("LEFT", 6, 30, 36), ("DOWN", 5, 110, 36),
        ("RIGHT", 7, 190, 36), ("SEL", 2, 298, 36), ("STA", 3, 374, 36), ("Y", 1, 488, 36),
        ("X", 9, 566, 0), ("B", 0, 566, 36), ("A", 8, 644, 36), ("R", 11, 718, 0),
    )
    for label, idx, dx, dy in layout:
        lit = bool(action[idx])
        w = 68 if len(label) > 2 else 54
        box = (x + dx, y + dy, x + dx + w, y + dy + 28)
        d.rounded_rectangle(box, 6, fill=GOOD if lit else (38, 46, 66))
        d.text(
            ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
            label,
            fill=BG if lit else MUTED,
            font=font(14, True),
            anchor="mm",
        )


class Sidebar:
    """1920x1080 ALttP split sidebar, hearts/pendants/crystals HUD, and SNES pad."""

    def __init__(self, t: Telemetry, *, title: str = "ALttP NMG Clean") -> None:
        self.t = t
        self.title = title
        self.badge = clean_badge_text(t.report)
        self.splits = t.splits.get("splits", {})
        self.visits = location_visits(t)
        self.visit_starts = np.array([v.start for v in self.visits], dtype=np.int64)
        self._chrome_key: tuple[Any, ...] | None = None
        self._chrome: np.ndarray | None = None
        self._pads: dict[int, np.ndarray] = {}
        self._tiles: dict[tuple[str, int, tuple[int, int, int]], np.ndarray] = {}

    def _visit_idx(self, frame: int) -> int:
        if len(self.visit_starts) == 0:
            return -1
        return max(0, int(np.searchsorted(self.visit_starts, frame, side="right")) - 1)

    def _done_splits(self, frame: int) -> int:
        return sum(1 for spec in NMG_SPLITS if spec.split_id in self.splits and self.splits[spec.split_id]["abs_frame"] <= frame + 1)

    def _paint_sidebar(self, canvas: Image.Image, frame: int) -> None:
        d = ImageDraw.Draw(canvas)
        sx, sy = SIDE_X, 24

        # Header panel (clocks stamped per-frame on top)
        d.rounded_rectangle((sx, sy, sx + SIDE_W - 1, sy + 132), 10, fill=PANEL)
        d.text((sx + 18, sy + 12), self.title, fill=TEXT, font=font(24, True))
        if self.badge:
            d.rounded_rectangle((sx + SIDE_W - 210, sy + 12, sx + SIDE_W - 16, sy + 40), 6, fill=(24, 72, 48))
            d.text((sx + SIDE_W - 113, sy + 26), self.badge, fill=GOOD, font=font(14, True), anchor="mm")
        d.text((sx + 18, sy + 56), "LEG CLOCK", fill=DIM, font=font(13, True))

        # Splits panel (17 ALttP NMG splits)
        sp_y = sy + 140
        sp_h = 468
        d.rounded_rectangle((sx, sp_y, sx + SIDE_W - 1, sp_y + sp_h), 10, fill=PANEL)
        d.text((sx + 18, sp_y + 10), "ALTTP NMG SPLITS", fill=MUTED, font=font(14, True))
        d.text((sx + 650, sp_y + 10), "TIME", fill=MUTED, font=font(14, True), anchor="ra")
        d.text((sx + SIDE_W - 18, sp_y + 10), "SEG", fill=MUTED, font=font(14, True), anchor="ra")

        done_count = self._done_splits(frame)
        active_marked = False
        for k, spec in enumerate(NMG_SPLITS):
            row_y = sp_y + 34 + k * 25
            hit = self.splits.get(spec.split_id)
            reached = hit is not None and hit["abs_frame"] <= frame + 1
            is_next = (not reached) and (not active_marked)
            if is_next:
                active_marked = True
                d.rounded_rectangle((sx + 8, row_y - 2, sx + SIDE_W - 8, row_y + 21), 5, fill=NOW)
            d.text(
                (sx + 18, row_y),
                spec.label,
                fill=TEXT if (reached or is_next) else MUTED,
                font=font(17, is_next),
            )
            if reached and hit is not None:
                d.text((sx + 650, row_y), hit["abs_clock"], fill=GOOD, font=font(17), anchor="ra")
                d.text((sx + SIDE_W - 18, row_y), format_rta(hit["segment_seconds"]), fill=TEXT, font=font(17), anchor="ra")
            else:
                d.text((sx + 650, row_y), "—", fill=DIM, font=font(17), anchor="ra")

        # HUD panel: HP Hearts + Pendants + Crystals + Items
        hud_y = sp_y + sp_h + 8
        hud_h = 158
        d.rounded_rectangle((sx, hud_y, sx + SIDE_W - 1, hud_y + hud_h), 10, fill=PANEL)
        hp = int(self.t.hp[frame])
        max_hp = int(self.t.max_hp[frame])
        d.text((sx + 18, hud_y + 10), f"LIFE  {hp / 8:.1f} / {max_hp / 8:.0f} HEARTS", fill=MUTED, font=font(14, True))
        total_hearts = min(20, max(0, max_hp // 8))
        for h_i in range(total_hearts):
            hx = sx + 26 + (h_i % 10) * 22
            hy = hud_y + 34 + (h_i // 10) * 20
            rem = hp - h_i * 8
            lvl = 2 if rem >= 8 else (1 if rem >= 4 else 0)
            _draw_heart(d, hx, hy, lvl)

        # Pendants (right of hearts)
        pend = int(self.t.pendants[frame])
        d.text((sx + 290, hud_y + 10), "PENDANTS", fill=MUTED, font=font(14, True))
        for idx, (lbl, mask, col) in enumerate(PENDANT_COLS):
            px = sx + 290 + idx * 44
            py = hud_y + 34
            got = bool(pend & mask)
            d.rounded_rectangle((px, py, px + 36, py + 32), 6, fill=col if got else (36, 44, 62))
            d.text((px + 18, py + 16), lbl, fill=BG if got else DIM, font=font(16, True), anchor="mm")

        # Crystals
        crys = int(self.t.crystals[frame])
        d.text((sx + 460, hud_y + 10), "CRYSTALS", fill=MUTED, font=font(14, True))
        for idx, (lbl, mask) in enumerate(CRYSTAL_ORDER):
            cx = sx + 460 + idx * 48
            cy = hud_y + 34
            got = bool(crys & mask)
            d.rounded_rectangle((cx, cy, cx + 40, cy + 32), 6, fill=(104, 206, 250) if got else (36, 44, 62))
            d.text((cx + 20, cy + 16), lbl, fill=BG if got else DIM, font=font(16, True), anchor="mm")

        # Quick gear line
        keys_v = int(self.t.keys[frame])
        key_str = "—" if keys_v == 0xFF else str(keys_v)
        gear = (
            f"SWORD Lv.{int(self.t.sword[frame])}   LAMP {'YES' if self.t.lamp[frame] else 'NO'}   "
            f"BOOTS {'YES' if self.t.boots[frame] else 'NO'}   KEYS {key_str}   "
            f"PROG {int(self.t.progress[frame])}   SPLITS {done_count}/{len(NMG_SPLITS)}"
        )
        d.text((sx + 18, hud_y + 124), gear, fill=TEXT, font=font(16))

        # Location panel
        loc_y = hud_y + hud_h + 8
        loc_h = 92
        d.rounded_rectangle((sx, loc_y, sx + SIDE_W - 1, loc_y + loc_h), 10, fill=PANEL)
        ind = bool(self.t.indoors[frame])
        lid = int(self.t.room_id[frame]) if ind else int(self.t.screen_id[frame])
        dw = bool(self.t.dark_world[frame])
        d.text((sx + 18, loc_y + 10), location_name(ind, lid, dw), fill=TEXT, font=font(22, True))
        coords = f"XY ({int(self.t.x[frame])}, {int(self.t.y[frame])}) · Layer {int(self.t.layer[frame])} · {'Dark World' if dw else 'Light World'}"
        d.text((sx + 18, loc_y + 52), coords, fill=MUTED, font=font(16))

        # Controller pad panel
        pad_y = loc_y + loc_h + 8
        d.rounded_rectangle((sx, pad_y, sx + SIDE_W - 1, H - 25), 10, fill=PANEL)

        # Bottom bar under gameplay
        d.rounded_rectangle((GAME_X, BAR_Y, GAME_X + BAR_W, BAR_Y + BAR_H), 10, fill=PANEL)
        leg, offset = self.t.locate(frame)
        d.text(
            (GAME_X + 18, BAR_Y + 14),
            f"LEG: {leg['leg_id']}  ·  {leg.get('name', '')}",
            fill=TEXT,
            font=font(20, True),
        )
        d.text(
            (GAME_X + 18, BAR_Y + 50),
            f"mode={leg.get('mode', '')}   leg_frame={offset:,}   abs_frame={frame + 1:,}/{len(self.t):,}",
            fill=MUTED,
            font=font(16),
        )
        # Progress bar across full tape
        bx, by, bw, bh = GAME_X + 18, BAR_Y + 86, BAR_W - 36, 12
        d.rounded_rectangle((bx, by, bx + bw, by + bh), 4, fill=(30, 38, 56))
        frac = min(1.0, max(0.0, (frame + 1) / max(1, len(self.t))))
        fw = max(4, int(round(bw * frac)))
        d.rounded_rectangle((bx, by, bx + fw, by + bh), 4, fill=GOOD)

    def _chrome_frame(self, frame: int) -> np.ndarray:
        key = (
            frame // SLOW,
            self._done_splits(frame),
            self._visit_idx(frame),
            int(self.t.hp[frame]),
            int(self.t.pendants[frame]),
            int(self.t.crystals[frame]),
        )
        if key != self._chrome_key or self._chrome is None:
            canvas = Image.new("RGB", (W, H), BG)
            self._paint_sidebar(canvas, frame)
            self._chrome_key = key
            self._chrome = np.array(canvas)
        return self._chrome

    def _stamp(self, buf: np.ndarray, x: int, y: int, text: str, face: Any, fill: tuple[int, int, int], *, right: bool = False) -> None:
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

        # Live Run Clock & Leg Clock
        self._stamp(buf, SIDE_X + SIDE_W - 22, 24 + 54, format_rta((frame + 1) / FPS), font(56, True), GOOD, right=True)
        _leg, offset = self.t.locate(frame)
        self._stamp(buf, SIDE_X + 18, 24 + 78, format_rta((offset + 1) / FPS), font(28), TEXT)

        # Live SNES pad overlay
        mask = int(self.t.pad[frame])
        pad = self._pads.get(mask)
        if pad is None:
            img = Image.new("RGB", (780, 68), PANEL)
            _draw_buttons(ImageDraw.Draw(img), 0, 0, self.t.actions[frame])
            pad = self._pads[mask] = np.array(img)
        pad_top = H - 25 - 68 - 10
        buf[pad_top : pad_top + pad.shape[0], SIDE_X + 22 : SIDE_X + 22 + pad.shape[1]] = pad
        return buf


def render(
    t: Telemetry, spans: Sequence[tuple[int, int]], out: Path, *, title: str = "ALttP NMG Clean",
) -> Path:
    """Render one or more frame spans into a 1080p60 MP4 with audio."""
    sidebar, rep = Sidebar(t, title=title), Replayer()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with FrameVideoWriter(
            out, width=W, height=H, fps=60, scale=1, crf=19, preset="veryfast",
            audio_rate=rep.audio_rate(),
        ) as writer:
            for start, end in spans:
                for i, obs, audio in rep.frames(t, start, end):
                    writer.write(sidebar.compose(obs, i), audio=audio)
    finally:
        rep.close()
    return out


def _checkpoint_spans(t: Telemetry, start: int, end: int) -> list[tuple[int, int]]:
    out_dir = review_dir(t.stem)
    cuts = [start]
    for _s, leg_end, leg in t.leg_bounds():
        if start < leg_end < end and (out_dir / f"leg_{leg['leg_id']}_leave.state").is_file():
            cuts.append(leg_end)
    cuts.append(end)
    return list(zip(cuts, cuts[1:]))


def _render_chunk(job: tuple[str, str, tuple[int, int], str, str]) -> float:
    stem_s, title, (start, end), vid_s, aud_s = job
    t = load_telemetry(Path(stem_s))
    sidebar = Sidebar(t, title=title)
    rep = Replayer()
    try:
        rate = rep.audio_rate()
        with FrameVideoWriter(
            Path(vid_s), width=W, height=H, fps=60, scale=1, crf=19, preset="veryfast", audio_rate=None
        ) as writer, open(aud_s, "wb") as pcm:
            for i, obs, audio in rep.frames(t, start, end):
                writer.write(sidebar.compose(obs, i))
                np.ascontiguousarray(audio, dtype=np.int16).tofile(pcm)
    finally:
        rep.close()
    return rate


def render_parallel(
    t: Telemetry, start: int, end: int, out: Path, *, title: str = "ALttP NMG Clean", workers: int = 4,
) -> Path:
    """Parallel 1080p60 render split across per-leg checkpoints and joined via ``ffmpeg``."""
    spans = _checkpoint_spans(t, start, end)
    if workers <= 1 or len(spans) <= 1:
        return render(t, [(start, end)], out, title=title)
    out = out.resolve()
    work = out.parent / f".{out.stem}.parts"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    jobs = [(t.stem, title, span, str(work / f"{k:03d}.mp4"), str(work / f"{k:03d}.s16le")) for k, span in enumerate(spans)]
    rate = 32000.0
    try:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
            for fut in as_completed([pool.submit(_render_chunk, job) for job in jobs]):
                rate = fut.result()
        (work / "videos.txt").write_text("".join(f"file '{job[3]}'\n" for job in jobs))
        with open(work / "audio.s16le", "wb") as joined:
            for job in jobs:
                with open(job[4], "rb") as pcm:
                    shutil.copyfileobj(pcm, joined)
        out.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
             "-i", str(work / "videos.txt"), "-f", "s16le", "-ar", str(int(rate)), "-ac", "2",
             "-i", str(work / "audio.s16le"), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", "-af", "apad", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg join failed: {res.stderr.strip()}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


__all__ = ["Replayer", "Sidebar", "clean_badge_text", "contact_sheet", "parse_clock", "render", "render_parallel"]
