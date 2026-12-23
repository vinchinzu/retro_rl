from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.env import make_env
from uwnh.rom_manager import GAME_ID, integration_ready
from uwnh.uwnh_cheats import apply_cheats, resolve_cheat_specs


def _ram_index_for_snes_address(env, address: int) -> int:
    offset = 0
    for base in sorted(env.data.memory.blocks):
        block = env.data.memory.blocks[base]
        if base <= address < base + len(block):
            return offset + (address - base)
        offset += len(block)
    raise ValueError(f"Address not present in env RAM blocks: 0x{address:X}")


class TestCheatRegistry(unittest.TestCase):
    def test_resolve_named_preset(self) -> None:
        resolved = resolve_cheat_specs(["sea-dev"])
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].name, "sea-dev")
        self.assertIn("7E201B80", resolved[0].codes)
        self.assertIn("7E661A7F", resolved[0].codes)
        self.assertIn("7E661C7F", resolved[0].codes)

    def test_resolve_raw_code(self) -> None:
        resolved = resolve_cheat_specs(["7E201B80"])
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].codes, ("7E201B80",))
        self.assertTrue(resolved[0].name.startswith("raw:"))

    def test_apply_cheats_calls_emulator(self) -> None:
        env = Mock()
        env.em = Mock()

        applied = apply_cheats(env, ["no-storms", "flagship-food"])

        self.assertEqual([preset.name for preset in applied], ["no-storms", "flagship-food"])
        self.assertEqual(
            [call.args[0] for call in env.em.add_cheat.call_args_list],
            ["7E201B80", "7E661C7F"],
        )


class TestCheatIntegration(unittest.TestCase):
    def _make_env_or_skip(self, state_name: str):
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state_name}.state"
        if not state_path.exists():
            self.skipTest(f"{state_name}.state is not present")
        try:
            return make_env(
                game=GAME_ID,
                state=state_name,
                game_dir=PROJECT_DIR,
                render_mode="rgb_array",
            )
        except Exception as exc:  # pragma: no cover - local emulator dependent
            self.skipTest(str(exc))

    def test_sea_dev_preset_pins_navigation_bytes(self) -> None:
        env = self._make_env_or_skip("WorldMap_Near_Lisbon")
        try:
            env.reset()
            apply_cheats(env, ["sea-dev"])
            for _ in range(120):
                env.step([0] * env.action_space.shape[0])

            ram = bytes(env.get_ram())
            self.assertEqual(ram[_ram_index_for_snes_address(env, 0x7E201B)], 0x80)
            self.assertEqual(ram[_ram_index_for_snes_address(env, 0x7E415E)], 0x00)
            self.assertEqual(ram[_ram_index_for_snes_address(env, 0x7E661A)], 0x7F)
            self.assertEqual(ram[_ram_index_for_snes_address(env, 0x7E661C)], 0x7F)
        finally:
            env.close()

    def test_sea_dev_max_adds_speed_boost(self) -> None:
        env = self._make_env_or_skip("WorldMap_Near_Lisbon")
        try:
            env.reset()
            apply_cheats(env, ["sea-dev-max"])
            for _ in range(30):
                env.step([0] * env.action_space.shape[0])

            ram = bytes(env.get_ram())
            self.assertEqual(ram[_ram_index_for_snes_address(env, 0x7E41EB)], 0xFF)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
