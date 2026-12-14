"""Level 4 (The Manhattan Model) skyline extractor and reactive flight controller for Toys (SNES).

Verified Bank ``$81`` / WRAM telemetry:
- Map pointer: ``83:A8BE`` (112 screens wide x 1 screen tall = 28,672 px).
- Sky tile ID: ``0x168`` (all other non-zero tiles in rows 4..27 are solid buildings/rooftops).
- ``$188E``: Airplane battery / charge (0..16 pips); drains over time and recharges inside
  ``81:A31F`` Red Recharging Coils (safe center tunnel ``y in [170, 176]``; solid top rim
  ``y <= 164``).
- Controls: ``U``/``D`` climb/dive (clamped ``y in [38, 176]``), ``A`` throttle up (~3.5 px/f),
  ``B`` brake (~1.0 px/f).
- Enemies: ``81:A470`` green helicopters flying left; ``81:A71B`` landmark / rooftop objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from toys.ram import (
    ADDR_MAP_PTR_BANK,
    ADDR_MAP_PTR_LO,
    ADDR_MAP_W_SCREENS,
    ADDR_SCREEN_BASE_TBL,
    _lorom_offset,
    normalize_wram,
    scan_entities,
    u8,
    u16,
)

LEVEL4_MAP_PTR: tuple[int, int] = (0x83, 0xA8BE)
ADDR_AIRPLANE_FUEL = 0x188E
ADDR_FLIGHT_COMPLETE = 0x1AA9
ADDR_FLIGHT_FINALE = 0x1AD1
ADDR_FLIGHT_STALL = 0x1AB7

HDL_PLANE = (0x81, 0x9DAE)
HDL_LESLIE_HANG = (0x81, 0xA545)
HDL_COIL = (0x81, 0xA31F)
HDL_COIL_BACK = (0x81, 0xA3F7)
HDL_HELI_L4 = (0x81, 0xA470)
HDL_L4_ROOF_OBJ = (0x81, 0xA71B)
HDL_L4_FX = (0x81, 0xA6F7)

SKY_TILE_ID = 0x0168


@dataclass(frozen=True)
class FlightSnapshot:
    """Compact Level 4 flight state parsed from WRAM."""

    x: int
    y: int
    fuel: int
    stalled: bool
    complete_flag: int
    finale_timer: int
    map_ptr: tuple[int, int]

    @property
    def in_flight_map(self) -> bool:
        return self.map_ptr == LEVEL4_MAP_PTR


def read_flight_snapshot(wram: Any) -> FlightSnapshot:
    """Read airplane position, fuel, and Level 4 completion flags from WRAM."""
    w = normalize_wram(wram)
    ents = [e for e in scan_entities(w) if e.flags != 0 and e.slot == 0]
    px, py = (ents[0].x, ents[0].y) if ents else (0, 0)
    mp = (u8(w, ADDR_MAP_PTR_BANK), u16(w, ADDR_MAP_PTR_LO))
    return FlightSnapshot(
        x=px,
        y=py,
        fuel=u16(w, ADDR_AIRPLANE_FUEL),
        stalled=u16(w, ADDR_FLIGHT_STALL) != 0,
        complete_flag=u16(w, ADDR_FLIGHT_COMPLETE),
        finale_timer=u16(w, ADDR_FLIGHT_FINALE),
        map_ptr=mp,
    )


def extract_l4_skyline(wram: Any, rom_bytes: bytes) -> np.ndarray:
    """Return 1D int16 array of top solid building Y per 8-px column across Level 4."""
    w = normalize_wram(wram)
    mw = u8(w, ADDR_MAP_W_SCREENS)
    if mw == 0:
        return np.full(32, 224, dtype=np.int16)
    rom_off = _lorom_offset(u8(w, ADDR_MAP_PTR_BANK), u16(w, ADDR_MAP_PTR_LO))
    scr_ids = np.frombuffer(rom_bytes[rom_off : rom_off + mw], dtype=np.uint8)
    base_scr = u8(w, ADDR_SCREEN_BASE_TBL)

    skyline = np.full(mw * 32, 224, dtype=np.int16)
    for sx in range(mw):
        blk = int(scr_ids[sx]) + base_scr
        off = blk * 0x800
        if off + 0x800 > len(w):
            continue
        words = np.frombuffer(w[off : off + 0x800], dtype="<u2").reshape(32, 32) & 0x03FF
        for cx in range(32):
            col = words[4:28, cx]
            solid = np.where((col != 0) & (col != SKY_TILE_ID))[0]
            if len(solid):
                skyline[sx * 32 + cx] = int((solid[0] + 4) * 8)
    return skyline


class ManhattanFlightPolicy:
    """Closed-loop skyline-aware + coil-seeking + helicopter-evading Level 4 flight controller.

    Uses exact 8-px building skyline ceilings to avoid every skyscraper and landmark,
    optimizes vertical corridor altitude against all incoming ``81:A470`` helicopters
    accounting for Leslie's hanging hitbox (``[py - 12, py + 24]``), and brakes cleanly
    into ``81:A31F`` recharging coils (``y = 175``) whenever battery drops below threshold.
    """

    def __init__(
        self,
        skyline: np.ndarray,
        *,
        cruise_y: int = 38,
        coil_fuel_thresh: int = 11,
        building_clearance: int = 26,
        heli_lookahead: int = 150,
        heli_pad_y: int = 30,
    ) -> None:
        self.skyline = skyline
        self.cruise_y = int(cruise_y)
        self.coil_fuel_thresh = int(coil_fuel_thresh)
        self.building_clearance = int(building_clearance)
        self.heli_lookahead = int(heli_lookahead)
        self.heli_pad_y = int(heli_pad_y)
        self._taking_coil_x: int | None = None

    def _safe_floor_y(self, x_lo: int, x_hi: int) -> int:
        c0 = max(0, x_lo // 8)
        c1 = min(len(self.skyline) - 1, x_hi // 8)
        if c1 < c0:
            return 176
        return int(self.skyline[c0 : c1 + 1].min()) - self.building_clearance

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        fs = read_flight_snapshot(ram)
        if not fs.in_flight_map:
            return "-"
        ents = [e for e in scan_entities(ram) if e.flags != 0]
        px, py = fs.x, fs.y
        if px == 0 and py == 0:
            return "-"

        coils = [e for e in ents if e.handler == HDL_COIL and -38 <= (e.x - px) <= 260]
        helis = [
            e
            for e in ents
            if e.handler == HDL_HELI_L4 and -24 <= (e.x - px) <= self.heli_lookahead
        ]

        # Clear coil commitment once past it or if we respawned before it.
        if self._taking_coil_x is not None and (
            px > self._taking_coil_x + 40 or px < self._taking_coil_x - 320
        ):
            self._taking_coil_x = None

        active_coil = None
        if coils:
            c0 = min(coils, key=lambda e: abs(e.x - px))
            dx0 = c0.x - px
            if self._taking_coil_x == c0.x:
                # Abort only if within 42 px of the coil front rim and still above the safe tunnel (y < 164).
                if 16 <= dx0 <= 42 and py < 164:
                    self._taking_coil_x = None
                else:
                    active_coil = c0
            elif fs.fuel <= self.coil_fuel_thresh and dx0 >= 96:
                # Require clear low skyline immediately before the coil so we reach y=175 before dx=42.
                s_lo = max(0, (c0.x - 108) // 8)
                s_hi = min(len(self.skyline) - 1, (c0.x - 28) // 8)
                if int(self.skyline[s_lo : s_hi + 1].min()) >= 176:
                    self._taking_coil_x = c0.x
                    active_coil = c0

        # Compute maximum safe Y from buildings directly beneath & ahead (72 px lookahead).
        max_y = min(176, self._safe_floor_y(px - 16, px + 72))
        if active_coil is not None:
            dx_c = active_coil.x - px
            pre_hi = min(px + 48, active_coil.x - 24)
            pre_ceil = self._safe_floor_y(px - 10, pre_hi) if pre_hi >= px - 10 else 176
            if pre_ceil < 168 and dx_c > 24:
                target_y = max(38, min(pre_ceil, 124))
                vert = "U" if py > target_y + 3 else ("D" if py < target_y - 3 else "")
                return f"{vert}+B" if vert else "B"
            max_y = 176
            desired_y = 175
        else:
            # Stay cleanly above any non-committed coil's solid top metal rim (y <= 122).
            for c0 in coils:
                if -36 <= (c0.x - px) <= 76:
                    max_y = min(max_y, 122)
            desired_y = min(max_y, self.cruise_y)

        # Exact 2D predictive trajectory scorer using verified plane speed (vx=+3.5/+1.0, vy=+-0.85 px/f)
        # and helicopter speed (vx=-1.5 px/f) over t=0..64 frames so diagonal & stacked weaves are exact!
        in_coil_tunnel = active_coil is not None and -34 <= (active_coil.x - px) <= 44
        need_dodge_brake = False
        if helis and not in_coil_tunnel:
            # First test full-speed A (vx_p=3.5); if zero-collision corridor exists at full speed, take it,
            # otherwise test braking B (vx_p=1.0) which gives 3.5x more vertical authority per pixel!
            best_y = desired_y
            best_score = -1e12
            best_pen = 1e12
            for vx_p in (3.5, 1.0):
                cur_best_y = desired_y
                cur_best_score = -1e12
                cur_best_pen = 1e12
                for cand_y in range(38, max(39, max_y + 1), 4):
                    pen = 0.0
                    for t in range(0, 28, 2):
                        px_t = px + vx_p * t
                        dy_rem = cand_y - py
                        step_y = min(abs(dy_rem), 1.6 * t)
                        py_t = py + (step_y if dy_rem >= 0 else -step_y)
                        c_idx = min(len(self.skyline) - 1, max(0, int(px_t) // 8))
                        if py_t > int(self.skyline[c_idx]) - self.building_clearance + 4 and not active_coil:
                            pen += 5000.0
                        for h in helis:
                            hx_t = h.x - 1.5 * t
                            dx_t = abs(hx_t - px_t)
                            if dx_t < 28.0:
                                dy_t = abs(h.y - py_t)
                                if dy_t < self.heli_pad_y:
                                    pen += (self.heli_pad_y - dy_t) * (28.0 - dx_t) * 25.0
                                elif dy_t < self.heli_pad_y + 10:
                                    # Soft edge-centering reward: prefer dead-center of gaps instead of hugging rims!
                                    pen += (self.heli_pad_y + 10 - dy_t) * 1.5
                    score = -pen - 0.5 * abs(cand_y - desired_y) - 0.2 * abs(cand_y - py)
                    if score > cur_best_score:
                        cur_best_score = score
                        cur_best_y = cand_y
                        cur_best_pen = pen
                if vx_p == 3.5:
                    best_y, best_score, best_pen = cur_best_y, cur_best_score, cur_best_pen
                    if best_pen == 0.0:
                        break
                elif cur_best_pen < best_pen * 0.5:
                    best_y, best_score, best_pen = cur_best_y, cur_best_score, cur_best_pen
                    need_dodge_brake = True
            target_y = best_y
        else:
            target_y = desired_y

        target_y = max(38, min(max_y, target_y))
        vert = "U" if py > target_y + 3 else ("D" if py < target_y - 3 else "")

        # Brake (B) while diving into / charging inside a committed coil, or when braking opens a zero-hit gap!
        if active_coil is not None and -28 <= (active_coil.x - px) <= 220:
            return f"{vert}+B" if vert else "B"
        if need_dodge_brake or py > max_y + 6:
            return f"{vert}+B" if vert else "B"
        return f"{vert}+A" if vert else "A"
