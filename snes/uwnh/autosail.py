"""World-map autosail helpers for Level 4.

These helpers hold a single compass direction on the world map, capture
periodic checkpoints (screenshot + settled RAM snapshot), and stop when
the ship leaves sea mode (enters a port, dialog, or overlay menu).

Confirmed world-map RAM fields:

- ``0x81BB`` (u16_le) ``world_x``: ship X on the world map. Matches the
  ROM port coordinate system (``map_config.PORT_TABLE``). World wraps
  horizontally at x=2048.
- ``0x81BD`` (u16_le) ``world_y``: ship Y on the world map. Decreases
  when sailing north. Verified: Lisbon y=358, Alexandria y≈417,
  Sailed_North y=267.
- ``0x6016`` (u8) ``port_rom_index``: canonical ROM port index. Lisbon=0,
  Seville=1, Alexandria=18, At Sea=255.
- ``0x81D5`` (u8) ``sea_input_dir``: helm heading. 0=N, 1=NE, 2=E,
  3=SE, 4=S, 5=SW, 6=W, 7=NW.
- ``0x0030`` (u8) ``menu_open``: screen classifier. After ~45 IDLE frames
  on the open sea it settles to 31. While the ship is *actively rowing*
  the byte cycles through many values (27, 28, 64, 80, 240, …) because
  background animations bump it. Do **not** use menu_open != 31 as a
  port-entry signal while sailing — it is only stable when the helm is
  idle for ~45 frames. The reliable sea→port signal is
  :attr:`Checkpoint.world_y` failing to advance two checkpoints in a
  row (ship has hit a coastline) or the full screen classifier
  identifying a dialog.
- ``0x0830`` (u16_le): a fast-moving world-map counter. NOT a position
  address — wraps unpredictably. Kept only as a freshness indicator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import pygame

from retro_harness.controls import action_from_snes_button_names
from .uwnh_state import UwnhState, read_state


ADDR_WORLD_Y = 0x0830
ADDR_SEA_DIR = 0x81D5
ADDR_MENU_OPEN = 0x0030
START_OVERLAY_MINIMAP_BOUNDS = (22, 47, 85, 99)

WORLD_MAP_MENU_OPEN = 31
SEA_DIR_BY_NAME: dict[str, int] = {
    "N": 0, "NE": 1, "E": 2, "SE": 3,
    "S": 4, "SW": 5, "W": 6, "NW": 7,
}
NAME_BY_SEA_DIR = {v: k for k, v in SEA_DIR_BY_NAME.items()}


@dataclass
class Checkpoint:
    frame: int
    world_y: int
    sea_dir: int
    menu_open: int
    screenshot_path: Path | None = None
    overlay_path: Path | None = None
    minimap_path: Path | None = None


@dataclass
class SailResult:
    frames: int
    stop_reason: str
    start_y: int
    end_y: int
    end_menu_open: int
    checkpoints: list[Checkpoint] = field(default_factory=list)


@dataclass
class StartOverlayCapture:
    overlay_obs: object
    overlay_state: UwnhState
    restored_state: UwnhState
    overlay_path: Path | None = None
    minimap_path: Path | None = None


def read_u16_le(ram, idx: int) -> int:
    return int(ram[idx]) | (int(ram[idx + 1]) << 8)


def idle_action(action_size: int) -> list[int]:
    return [0] * action_size


def settled_ram(env, idle_frames: int = 8):
    """Step ``idle_frames`` of IDLE so ``menu_open`` et al. stabilise, then
    return the current RAM view."""

    action = idle_action(env.action_space.shape[0])
    for _ in range(idle_frames):
        env.step(action)
    return env.get_ram()


def save_obs_png(obs, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    surface = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
    pygame.image.save(surface, str(path))
    return path


def crop_minimap(obs, bounds: tuple[int, int, int, int] = START_OVERLAY_MINIMAP_BOUNDS):
    left, top, right, bottom = bounds
    return obs[top:bottom, left:right].copy()


def capture_start_overlay(
    env,
    *,
    overlay_path: Path | None = None,
    minimap_path: Path | None = None,
    open_frames: int = 8,
    settle_frames: int = 180,
    close_frames: int = 180,
) -> StartOverlayCapture:
    """Open the START world-map overlay, capture it, then return to sea mode."""

    action_size = env.action_space.shape[0]

    def run(button_names: tuple[str, ...], frames: int):
        action = action_from_snes_button_names(button_names, action_size=action_size)
        obs = None
        for _ in range(frames):
            obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                break
        return obs

    run(("START",), open_frames)
    overlay_obs = run(("IDLE",), settle_frames)
    overlay_state = read_state(env.get_ram())

    saved_overlay_path = None
    saved_minimap_path = None
    if overlay_obs is not None and overlay_path is not None:
        saved_overlay_path = save_obs_png(overlay_obs, overlay_path)
    if overlay_obs is not None and minimap_path is not None:
        saved_minimap_path = save_obs_png(crop_minimap(overlay_obs), minimap_path)

    run(("B",), 8)
    run(("IDLE",), close_frames)
    restored_state = read_state(env.get_ram())

    return StartOverlayCapture(
        overlay_obs=overlay_obs,
        overlay_state=overlay_state,
        restored_state=restored_state,
        overlay_path=saved_overlay_path,
        minimap_path=saved_minimap_path,
    )


def _build_heading_action(env, sea_dir_name: str):
    """Build a held-action that represents "row in direction ``sea_dir_name``".

    UWNH world-map helm: pressing UP thrusts forward along the current
    heading, while LEFT/RIGHT pivot the heading. To sail a pure compass
    direction we hold the raw D-pad button(s) that match the 8-way
    ``sea_input_dir`` encoding, and additionally hold UP to keep the
    ship rowing through wind drag.
    """

    from retro_harness.controls import action_from_snes_button_names

    directional = {
        "N": ("UP",),
        "NE": ("UP", "RIGHT"),
        "E": ("RIGHT",),
        "SE": ("DOWN", "RIGHT"),
        "S": ("DOWN",),
        "SW": ("DOWN", "LEFT"),
        "W": ("LEFT",),
        "NW": ("UP", "LEFT"),
    }
    if sea_dir_name not in directional:
        raise ValueError(f"unknown sea_dir_name: {sea_dir_name}")
    names = directional[sea_dir_name]
    return action_from_snes_button_names(
        tuple(names), action_size=env.action_space.shape[0]
    )


def autosail(
    env,
    *,
    heading: str = "N",
    max_frames: int = 1800,
    checkpoint_interval: int = 120,
    screenshot_dir: Path | None = None,
    stop_on_stall: bool = False,
    stall_delta: int = 20,
    idle_settle_frames: int = 8,
    overlay_dir: Path | None = None,
    overlay_settle_frames: int = 180,
    overlay_close_frames: int = 180,
    on_checkpoint: Callable[[Checkpoint, object], None] | None = None,
) -> SailResult:
    """Hold a compass heading until a stop condition is met.

    Stop conditions:

    - Two consecutive checkpoints advance ``world_y`` by less than
      ``stall_delta`` (ship is stuck against land or docked). Axis is
      based on the ``heading`` argument: Y for N/S headings, no stall
      check for E/W/diagonal headings.
    - ``max_frames`` worth of held input has been consumed.

    The function is reentrant: it uses whatever state ``env`` is already
    in, and leaves ``env`` with the ship at its final position.
    """

    held = _build_heading_action(env, heading)
    ram = settled_ram(env, idle_frames=idle_settle_frames)
    start_y = read_u16_le(ram, ADDR_WORLD_Y)

    # Only check for stall on pure N/S headings: E/W/diagonal don't
    # guarantee monotonic Y progress.
    check_stall = stop_on_stall and heading in {"N", "S"}
    y_direction = -1 if heading == "N" else 1 if heading == "S" else 0

    checkpoints: list[Checkpoint] = []

    def record(frame: int, obs) -> Checkpoint:
        # Settle RAM with a few IDLE frames so menu_open isn't caught
        # mid-pulse. These IDLE frames do NOT count toward max_frames.
        ram_s = settled_ram(env, idle_frames=idle_settle_frames)
        cp = Checkpoint(
            frame=frame,
            world_y=read_u16_le(ram_s, ADDR_WORLD_Y),
            sea_dir=int(ram_s[ADDR_SEA_DIR]),
            menu_open=int(ram_s[ADDR_MENU_OPEN]),
        )
        if screenshot_dir is not None:
            name = (
                f"f{frame:05d}_y{cp.world_y:05d}_dir{cp.sea_dir}_mo{cp.menu_open}.png"
            )
            cp.screenshot_path = save_obs_png(obs, screenshot_dir / name)
        if overlay_dir is not None:
            overlay = capture_start_overlay(
                env,
                overlay_path=overlay_dir / f"f{frame:05d}_start_overlay.png",
                minimap_path=overlay_dir / f"f{frame:05d}_minimap.png",
                settle_frames=overlay_settle_frames,
                close_frames=overlay_close_frames,
            )
            cp.overlay_path = overlay.overlay_path
            cp.minimap_path = overlay.minimap_path
        checkpoints.append(cp)
        if on_checkpoint is not None:
            on_checkpoint(cp, obs)
        return cp

    obs = None
    frame = 0
    stop_reason = "max_frames"
    while frame < max_frames:
        remaining = min(checkpoint_interval, max_frames - frame)
        for _ in range(remaining):
            obs, _, term, trunc, _ = env.step(held)
            frame += 1
            if term or trunc:
                stop_reason = "env_terminated"
                break
        cp = record(frame, obs)
        if stop_reason == "env_terminated":
            break
        if check_stall and len(checkpoints) >= 2:
            prev = checkpoints[-2]
            advance = (cp.world_y - prev.world_y) * y_direction
            if advance < stall_delta:
                stop_reason = (
                    f"stalled:advance={advance}<{stall_delta} "
                    f"(y {prev.world_y}->{cp.world_y})"
                )
                break

    ram_final = env.get_ram()
    return SailResult(
        frames=frame,
        stop_reason=stop_reason,
        start_y=start_y,
        end_y=read_u16_le(ram_final, ADDR_WORLD_Y),
        end_menu_open=int(ram_final[ADDR_MENU_OPEN]),
        checkpoints=checkpoints,
    )


def write_trace_csv(result: SailResult, path: Path) -> Path:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "frame",
                "world_y",
                "sea_dir",
                "sea_dir_name",
                "menu_open",
                "screenshot",
                "start_overlay",
                "minimap",
            ]
        )
        for cp in result.checkpoints:
            writer.writerow(
                [
                    cp.frame,
                    cp.world_y,
                    cp.sea_dir,
                    NAME_BY_SEA_DIR.get(cp.sea_dir, "?"),
                    cp.menu_open,
                    cp.screenshot_path.name if cp.screenshot_path else "",
                    cp.overlay_path.name if cp.overlay_path else "",
                    cp.minimap_path.name if cp.minimap_path else "",
                ]
            )
    return path
