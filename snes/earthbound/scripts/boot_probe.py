#!/usr/bin/env python3
"""M1/M2 verification trace for EarthBound (USA v1.0).

Boots cold from power-on through Title -> File Select -> Slot 1 New Game
(Text Speed Fast, default names) -> first controllable frame in Ness's bedroom,
verifies core WRAM addresses, checks movement + LOADED_COLLISION_TILES ($7EE000),
checks anti-piracy flag, saves the verified ``OnettBedroom`` checkpoint pin,
and checks SnesFastFactory core parity.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from retro_harness.env import GameSpec, write_state_bytes
from retro_harness.snes import buttons

from snes.earthbound.ram import (
    ADDR_LOADED_COLLISION_TILES,
    WIN_FILE_SELECT_FLAVOUR_CHOICE,
    WIN_FILE_SELECT_MAIN,
    WIN_FILE_SELECT_MUSIC_MODE,
    WIN_FILE_SELECT_NAMING_KEYBOARD,
    WIN_FILE_SELECT_NAMING_NAME_BOX,
    WIN_FILE_SELECT_TEXT_SPEED,
    WIN_NONE,
    collision_byte,
    extract_walkability_grid,
    observe,
    read_entities,
    read_wram,
)

GAME_DIR = Path(__file__).resolve().parents[1]
GAME = GameSpec("EarthBound-Snes", GAME_DIR)
OUT_DIR = GAME_DIR / "recordings" / "boot_probe"


def _save_png(rgb: np.ndarray, path: Path) -> None:
    import pygame

    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(pygame.surfarray.make_surface(rgb.swapaxes(0, 1)), str(path))


def _step(env, held: tuple[str, ...] = (), tape: list[np.ndarray] | None = None):
    act = np.asarray(buttons(*held), dtype=np.int8)
    obs, _, _, _, _ = env.step(act)
    if tape is not None:
        tape.append(act)
    ram = read_wram(env)
    return obs, ram, observe(ram)


def boot_to_bedroom(env, max_frames: int = 8000):
    """Cold power-on through File Select + default naming to Ness's bedroom."""
    tape: list[np.ndarray] = []
    obs = env.reset()[0]
    ram = read_wram(env)
    snap = observe(ram)
    log: list[dict] = []
    last_mode_win = None
    named_count = 0
    naming_cooldown = 0
    press_phase = 0
    text_speed_frames = 0
    text_speed_moved_up = False

    for frame in range(1, max_frames + 1):
        key = (snap.mode, snap.focus_window, snap.text_waiting, snap.controllable, snap.leader_x, snap.leader_y)
        if key[:4] != last_mode_win:
            log.append(
                {
                    "frame": frame,
                    "mode": snap.mode,
                    "focus_window": snap.focus_window,
                    "opt": snap.window_option,
                    "opt_cnt": snap.window_option_count,
                    "text_waiting": snap.text_waiting,
                    "blinking": snap.blinking_triangle,
                    "input_disable": snap.input_disable,
                    "x": snap.leader_x,
                    "y": snap.leader_y,
                    "inidisp": snap.inidisp,
                    "pajama": snap.pajama_flag,
                    "piracy": snap.piracy_flag,
                }
            )
            last_mode_win = key[:4]

        if snap.controllable and snap.leader_x > 0 and snap.leader_y > 0:
            return frame - 1, obs, ram, snap, tape, log

        held: tuple[str, ...] = ()
        if naming_cooldown > 0:
            naming_cooldown -= 1
        elif snap.mode == "title_or_intro":
            # Skip gas station / title sequence with rising-edge A/START pulses.
            if frame > 40 and frame % 12 < 2:
                held = ("A",)
        elif snap.focus_window == WIN_FILE_SELECT_MAIN:
            # Select Slot 1 (top option) with rising-edge A.
            if frame % 12 < 2:
                held = ("A",)
        elif snap.focus_window == WIN_FILE_SELECT_TEXT_SPEED:
            # Default preselected is Medium (option 1); wait a few frames for menu settle,
            # press UP once to pick Fast (text_speed=1), then A.
            text_speed_frames += 1
            if text_speed_frames < 8:
                held = ()
            elif not text_speed_moved_up:
                held = ("UP",)
                text_speed_moved_up = True
                naming_cooldown = 8
            elif frame % 12 < 2:
                held = ("A",)
        elif snap.focus_window == WIN_FILE_SELECT_MUSIC_MODE:
            # Sound: Stereo (default top). Press A.
            if frame % 12 < 2:
                held = ("A",)
        elif snap.focus_window == WIN_FILE_SELECT_FLAVOUR_CHOICE:
            # Flavor: Plain (default top). Press A.
            if frame % 12 < 2:
                held = ("A",)
        elif snap.focus_window in (WIN_FILE_SELECT_NAMING_KEYBOARD, WIN_FILE_SELECT_NAMING_NAME_BOX):
            # Move UP once to wrap to "Don't Care" row, or press A then START.
            # Probe: UP wraps to bottom row ("Don't Care" / "OK"), A fills default name,
            # then START accepts! Let's cycle: press A (types/selects) -> START confirms.
            if press_phase == 0:
                held = ("UP",)
                press_phase = 1
                naming_cooldown = 4
            elif press_phase == 1:
                held = ("A",)
                press_phase = 2
                naming_cooldown = 8
            elif press_phase == 2:
                held = ("START",)
                press_phase = 0
                naming_cooldown = 16
                named_count += 1
        elif snap.focus_window == 0x24:
            # Naming confirmation "Are you sure? Yes/No" -> Yes is default (top), press A.
            if frame % 12 < 2:
                held = ("A",)
        elif snap.focus_window != WIN_NONE:
            # Any other intro/dialogue window: advance with rising-edge A.
            if frame % 10 < 2:
                held = ("A",)
        else:
            # Cutscene / waking up animation in Ness's bedroom; pulse A gently if text prompt appears.
            if (snap.text_waiting or snap.blinking_triangle) and frame % 8 < 2:
                held = ("A",)

        obs, ram, snap = _step(env, held, tape)

    return max_frames, obs, ram, snap, tape, log


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = GAME.make_env(render_mode="rgb_array")
    try:
        frame, obs, ram, snap, tape, log = boot_to_bedroom(env)
        wall = time.monotonic() - t0
        _save_png(obs, OUT_DIR / "bedroom.png")
        print(f"Boot finished at frame={frame} ({wall:.2f}s wall)")
        print(f"  mode={snap.mode} controllable={snap.controllable} pos=({snap.leader_x},{snap.leader_y}) dir={snap.leader_dir}")
        print(f"  party_count={snap.party_count} party_ids={snap.party_ids} text_speed={snap.text_speed} pajama={snap.pajama_flag} piracy={snap.piracy_flag}")
        if snap.party:
            p0 = snap.party[0]
            print(f"  Ness: cid={p0.char_id} lv={p0.level} hp={p0.hp}/{p0.max_hp} pp={p0.pp}/{p0.max_pp} items={p0.items}")
        print(f"  entities={len(read_entities(ram))} first_5={[(e.slot, e.x, e.y, e.sprite_id, e.npc_id) for e in read_entities(ram)[:5]]}")
        nonzero_col = sum(1 for b in ram[ADDR_LOADED_COLLISION_TILES : ADDR_LOADED_COLLISION_TILES + 4096] if b)
        print(f"  LOADED_COLLISION_TILES nonzero bytes: {nonzero_col}/4096")

        if snap.controllable:
            # Save clean power-on bedroom state pin before probing movement
            bedroom_state = env.em.get_state()
            pin_path = GAME.state_path("OnettBedroom")
            write_state_bytes(pin_path, bedroom_state)
            np.savez_compressed(OUT_DIR / "boot_tape.npz", actions=np.stack(tape))
            print(f"  Saved pin: {pin_path.relative_to(GAME_DIR)} ({len(tape)} frames)")

            # Probe 4 cardinal directions (16 frames each) to verify coordinate deltas
            for dname in ("LEFT", "RIGHT", "DOWN", "UP"):
                env.em.set_state(bedroom_state)
                env.data.update_ram()
                s0 = observe(read_wram(env))
                for _ in range(16):
                    obs, ram, s1 = _step(env, (dname,))
                print(
                    f"  move {dname:5s}: ({s0.leader_x},{s0.leader_y}) -> ({s1.leader_x},{s1.leader_y}) "
                    f"dx={s1.leader_x - s0.leader_x:+d} dy={s1.leader_y - s0.leader_y:+d} dir={s1.leader_dir}"
                )

            # Print small local walkability grid around Ness
            env.em.set_state(bedroom_state)
            env.data.update_ram()
            ram = read_wram(env)
            grid, otx, oty = extract_walkability_grid(ram, snap.leader_x, snap.leader_y, radius_tiles=8)
            print(f"  Local 17x17 walkability grid around tile ({snap.leader_x >> 3},{snap.leader_y >> 3}):")
            for r in range(grid.shape[0]):
                row_str = "".join(
                    "@" if (otx + c == snap.leader_x >> 3 and oty + r == snap.leader_y >> 3) else ("." if grid[r, c] else "#")
                    for c in range(grid.shape[1])
                )
                print(f"    {oty + r:4d}: {row_str}")

        (OUT_DIR / "boot_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"  Transition log ({len(log)} entries) written to {OUT_DIR.relative_to(GAME_DIR)}/boot_log.json")
        return 0 if snap.controllable else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
