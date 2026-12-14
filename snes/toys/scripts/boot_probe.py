"""Boot Toys (SNES) from cold reset, verify Level 1 gameplay, and save Stage1.state."""

from __future__ import annotations

from retro_harness.repo import ensure_import_paths

ensure_import_paths()

from retro_harness.boot_probe import BootProbeConfig, main_boot_probe, run_boot_probe
from toys.menus import boot_to_stage1_script
from toys.paths import GAME, GAME_DIR, RECORDINGS_DIR, STAGE1_STATE
from toys.ram import parse_game_state


def _extras(state) -> str:
    return (
        f"pos=({state.player_x},{state.player_y}) "
        f"lives={state.lives} pow={state.health} "
        f"cams={state.extras['cams_destroyed']}/{state.extras['cams_total']} "
        f"def={state.extras['defenders_left']}"
    )


CFG = BootProbeConfig(
    game=GAME,
    game_dir=GAME_DIR,
    recordings_dir=RECORDINGS_DIR,
    script=boot_to_stage1_script,
    parse_state=parse_game_state,
    state_name=STAGE1_STATE,
    screenshot_name="boot_stage1.png",
    label="STAGE1",
    require_playing=True,
    walk_frames=24,
    walk_button="UP",
    extras_fmt=_extras,
)


def run_probe(*, save_stage1: bool = True) -> int:
    """Reach Level 1 from cold power-on, verify gameplay & motion, and save Stage1.state."""
    return run_boot_probe(CFG, save=save_stage1)


def main() -> None:
    """CLI entry point."""
    raise SystemExit(main_boot_probe(CFG, walk_default=24))


if __name__ == "__main__":
    main()
