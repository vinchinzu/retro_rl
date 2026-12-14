"""Pure-telemetry finding detectors for ALttP runs: pauses, dithers, and damage.

Runs completely offline over :class:`alttp.review.telemetry.Telemetry` arrays
without booting a ROM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

import numpy as np

from alttp.review.telemetry import Telemetry
from alttp.splice.assemble import FPS, GAME_MODE_INDOORS, GAME_MODE_OVERWORLD

# SNES-12 button column indices (retro_harness.controls.SNES_BUTTON_NAMES).
_UP, _DOWN, _LEFT, _RIGHT = 4, 5, 6, 7


@dataclass(frozen=True)
class LocationVisit:
    """One contiguous stay in an indoor room or overworld screen."""

    indoors: bool
    location_id: int
    dark_world: bool
    start: int
    end: int
    nth: int

    @property
    def frames(self) -> int:
        return self.end - self.start

    @property
    def key(self) -> tuple[bool, int, bool, int]:
        return (self.indoors, self.location_id, self.dark_world, self.nth)


@dataclass(frozen=True)
class Finding:
    """One detected visual/timing defect on a traced ALttP tape."""

    kind: str  # pause | dither | damage
    start: int
    end: int
    indoors: bool
    location_id: int
    dark_world: bool
    leg_id: str
    offset: int
    cost: int  # frames sat through; damage weighted as eighth_hearts * 15
    detail: str
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def control_mask(t: Telemetry) -> np.ndarray:
    """True on frames where Link has normal indoor or overworld control."""
    return ((t.mode == GAME_MODE_INDOORS) | (t.mode == GAME_MODE_OVERWORLD)) & (t.sub == 0)


def location_visits(t: Telemetry) -> list[LocationVisit]:
    """Segment the tape into contiguous indoor-room / overworld-screen visits."""
    n = len(t)
    if n == 0:
        return []
    loc = np.where(t.indoors > 0, t.room_id.astype(np.int32), t.screen_id.astype(np.int32))
    key_arr = (
        (t.indoors.astype(np.int32) << 20)
        | (t.dark_world.astype(np.int32) << 19)
        | (loc & 0xFFFF)
    )
    edges = [0, *(np.flatnonzero(np.diff(key_arr)) + 1).tolist(), n]
    seen: dict[tuple[bool, int, bool], int] = {}
    out: list[LocationVisit] = []
    play = (t.mode == GAME_MODE_INDOORS) | (t.mode == GAME_MODE_OVERWORLD)
    for s, e in zip(edges, edges[1:]):
        if not play[s:e].any():
            continue
        ind = bool(t.indoors[s])
        dw = bool(t.dark_world[s])
        lid = int(loc[s])
        k = (ind, lid, dw)
        nth = seen.get(k, 0)
        seen[k] = nth + 1
        out.append(LocationVisit(ind, lid, dw, s, e, nth))
    return out


def _runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    if len(mask) == 0:
        return
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for s, e in zip(edges[::2], edges[1::2]):
        yield int(s), int(e)


def _merge(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in runs:
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _make_finding(
    t: Telemetry,
    kind: str,
    start: int,
    end: int,
    cost: int,
    detail: str,
    tags: tuple[str, ...] = (),
) -> Finding:
    leg, offset = t.locate(start)
    ind = bool(t.indoors[start])
    lid = int(t.room_id[start]) if ind else int(t.screen_id[start])
    dw = bool(t.dark_world[start])
    return Finding(
        kind=kind,
        start=start,
        end=end,
        indoors=ind,
        location_id=lid,
        dark_world=dw,
        leg_id=str(leg["leg_id"]),
        offset=offset,
        cost=cost,
        detail=detail,
        tags=tags,
    )


def pauses(t: Telemetry, *, min_frames: int = 90) -> list[Finding]:
    """Detect stretches > ``min_frames`` in control with no position or location progress."""
    n = len(t)
    if n < 2:
        return []
    dx = np.zeros(n, dtype=np.int32)
    dy = np.zeros(n, dtype=np.int32)
    dx[1:] = np.abs(np.diff(t.x.astype(np.int32)))
    dy[1:] = np.abs(np.diff(t.y.astype(np.int32)))
    same_loc = np.ones(n, dtype=bool)
    same_loc[1:] = (
        (np.diff(t.indoors.astype(np.int16)) == 0)
        & (np.diff(t.room_id.astype(np.int32)) == 0)
        & (np.diff(t.screen_id.astype(np.int16)) == 0)
        & (np.diff(t.mode.astype(np.int16)) == 0)
    )
    still = control_mask(t) & (dx == 0) & (dy == 0) & same_loc
    out: list[Finding] = []
    for s, e in _merge(list(_runs(still)), gap=4):
        dur = e - s
        if dur <= min_frames:
            continue
        held = float(t.actions[s:e].any(axis=1).mean()) if e > s else 0.0
        what = "stuck holding input" if held > 0.5 else "standing idle"
        tags = ("input_stuck",) if held > 0.5 else ("idle",)
        out.append(
            _make_finding(
                t,
                "pause",
                s,
                e,
                dur,
                f"{what} {dur / FPS:.2f}s ({dur}f) at ({int(t.x[s])},{int(t.y[s])})",
                tags,
            )
        )
    return out


def dithers(
    t: Telemetry,
    *,
    window: int = 90,
    min_reversals: int = 6,
    max_travel: int = 32,
) -> list[Finding]:
    """Detect back-and-forth D-pad oscillation with small net travel while in control."""
    n = len(t)
    if n < window:
        return []
    horiz = t.actions[:, _RIGHT].astype(np.int8) - t.actions[:, _LEFT].astype(np.int8)
    vert = t.actions[:, _DOWN].astype(np.int8) - t.actions[:, _UP].astype(np.int8)
    rev = np.zeros(n, dtype=np.int32)
    rev[1:] = (
        ((horiz[1:] != horiz[:-1]) & (horiz[1:] != 0))
        | ((vert[1:] != vert[:-1]) & (vert[1:] != 0))
    ).astype(np.int32)
    csum = np.concatenate(([0], np.cumsum(rev)))
    ok = control_mask(t)
    bad = np.zeros(n, dtype=bool)
    for end in range(window, n, 3):
        start = end - window
        if csum[end] - csum[start] < min_reversals or not ok[start:end].all():
            continue
        if (
            int(np.ptp(t.x[start:end])) <= max_travel
            and int(np.ptp(t.y[start:end])) <= max_travel
        ):
            bad[start:end] = True
    out: list[Finding] = []
    for s, e in _merge(list(_runs(bad)), gap=15):
        revs = int(csum[e] - csum[s])
        out.append(
            _make_finding(
                t,
                "dither",
                s,
                e,
                e - s,
                f"{revs} D-pad reversals in {(e - s) / FPS:.1f}s near ({int(t.x[s])},{int(t.y[s])})",
            )
        )
    return out


def damage(t: Telemetry, *, group: int = 90) -> list[Finding]:
    """Detect HP drops during live gameplay, grouped into hit windows."""
    n = len(t)
    if n < 2:
        return []
    hp = t.hp.astype(np.int32)
    drop = np.zeros(n, dtype=np.int32)
    drop[1:] = np.maximum(hp[:-1] - hp[1:], 0)
    play = (t.mode == GAME_MODE_INDOORS) | (t.mode == GAME_MODE_OVERWORLD)
    drop[~play] = 0
    hits = np.flatnonzero(drop > 0)
    if len(hits) == 0:
        return []
    out: list[Finding] = []
    for s, e in _merge([(int(i), int(i) + 1) for i in hits], gap=group):
        lost = int(drop[s:e].sum())
        if lost <= 0:
            continue
        hearts = lost / 8.0
        hp_after = int(t.hp[min(e - 1, n - 1)])
        out.append(
            _make_finding(
                t,
                "damage",
                s,
                e,
                lost * 15,
                f"-{hearts:.1f} hearts (-{lost} HP -> {hp_after}/{int(t.max_hp[s])}) at ({int(t.x[s])},{int(t.y[s])})",
            )
        )
    return out


def find_all(t: Telemetry) -> list[Finding]:
    """Run all defect detectors and return findings sorted chronologically."""
    return sorted([*pauses(t), *dithers(t), *damage(t)], key=lambda f: f.start)


__all__ = [
    "Finding",
    "LocationVisit",
    "control_mask",
    "damage",
    "dithers",
    "find_all",
    "location_visits",
    "pauses",
]
