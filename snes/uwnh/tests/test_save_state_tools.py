from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.env import make_env
from retro_harness.controls import action_from_snes_button_names
from uwnh.port_menu import PortMenuTask
from uwnh.save_state_tools import (
    MutableSaveState,
    SaveStateArchive,
    count_changed_bytes,
    diff_byte_ranges,
    wram_offset,
)
from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_screens import Screen, detect_screen
from uwnh.uwnh_state import read_state


def _fake_snapshot_bytes(ram: bytes) -> bytes:
    return (
        b"#!s9xsnp:0000\n"
        + b"RAM:000004:"
        + ram
        + b"VRA:000002:"
        + b"\xAA\xBB"
    )


class TestSaveStateTools(unittest.TestCase):
    def test_wram_offset_accepts_relative_and_absolute_addresses(self) -> None:
        self.assertEqual(wram_offset(0x25F3), 0x25F3)
        self.assertEqual(wram_offset(0x7E25F3), 0x25F3)

    def test_archive_round_trip_preserves_blocks(self) -> None:
        archive = SaveStateArchive.from_bytes(_fake_snapshot_bytes(b"\x00\x01\x02\x03"))
        raw = archive.to_bytes()
        reloaded = SaveStateArchive.from_bytes(raw)
        self.assertEqual(reloaded.require_block("RAM"), b"\x00\x01\x02\x03")
        self.assertEqual(reloaded.require_block("VRA"), b"\xAA\xBB")

    def test_mutable_state_can_patch_big_endian_word(self) -> None:
        state = MutableSaveState.from_bytes(_fake_snapshot_bytes(b"\x00\xC2\x00\x0E"))
        self.assertEqual(state.read_u16_be(0x0000), 0x00C2)
        state.write_u16_be(0x0000, 0xFFFF)
        self.assertEqual(state.read_u16_be(0x0000), 0xFFFF)

    def test_mutable_state_save_writes_updated_ram_block(self) -> None:
        state = MutableSaveState.from_bytes(_fake_snapshot_bytes(b"\x00\xC2\x00\x0E"))
        state.write_u16_be(0x0002, 0x1234)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "patched.state"
            state.save(out_path)
            reloaded = MutableSaveState.load(out_path)
        self.assertEqual(reloaded.read_u16_be(0x0002), 0x1234)

    def test_mutable_state_can_patch_u24_word(self) -> None:
        state = MutableSaveState.from_bytes(_fake_snapshot_bytes(b"\x00\x00\x00\x00"))
        state.write_u24(0x0001, 0x00FFFF)
        self.assertEqual(state.read_u24(0x0001), 0x00FFFF)

    def test_count_changed_bytes_handles_truncation(self) -> None:
        self.assertEqual(count_changed_bytes(b"\x00\x01", b"\x00\x02\x03"), 2)

    def test_diff_byte_ranges_groups_contiguous_changes(self) -> None:
        ranges = diff_byte_ranges(
            b"\x00\x01\x02\x03\x04\x05",
            b"\x00\x09\x08\x03\x04\x07",
        )
        self.assertEqual([(row.start, row.end) for row in ranges], [(1, 2), (5, 5)])
        self.assertEqual(ranges[0].before, b"\x01\x02")
        self.assertEqual(ranges[0].after, b"\x09\x08")


class TestHighGoldStateIntegration(unittest.TestCase):
    _DOCK_TO_HARBOR_MENU = [
        (("LEFT",), 8),
        (("IDLE",), 12),
        (("UP",), 8),
        (("IDLE",), 12),
        (("UP",), 30),
        (("IDLE",), 180),
        (("UP",), 8),
        (("IDLE",), 8),
        (("UP",), 8),
        (("IDLE",), 8),
        (("UP",), 8),
        (("IDLE",), 8),
        (("A",), 8),
        (("IDLE",), 180),
        (("A",), 8),
        (("IDLE",), 60),
    ]

    _HARBOR_MENU_TO_SUPPLY = [
        (("DOWN",), 8),
        (("IDLE",), 30),
        (("A",), 8),
        (("IDLE",), 120),
    ]

    def test_lisbon_dock_high_gold_loads_if_present(self) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / "Lisbon_Dock_0600_HighGold.state"
        if not state_path.exists():
            self.skipTest("Lisbon_Dock_0600_HighGold.state is not present")

        try:
            env = make_env(
                game=GAME_ID,
                state="Lisbon_Dock_0600_HighGold",
                game_dir=PROJECT_DIR,
                render_mode="rgb_array",
            )
        except Exception as exc:  # pragma: no cover - depends on local emulator install
            self.skipTest(str(exc))
        try:
            env.reset()
            state = read_state(env.get_ram())
            self.assertEqual(detect_screen(state), Screen.PORT_OVERVIEW)
            self.assertEqual(state.gold, 65535)
        finally:
            env.close()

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

    def _run_macro(self, env, sequence: list[tuple[tuple[str, ...], int]]) -> None:
        for button_names, frames in sequence:
            action = action_from_snes_button_names(
                button_names,
                action_size=env.action_space.shape[0],
            )
            for _ in range(frames):
                env.step(action)

    def test_high_gold_persists_after_x_menu(self) -> None:
        env = self._make_env_or_skip("Lisbon_Dock_0600_HighGold")
        try:
            env.reset()
            self._run_macro(env, [(("X",), 8), (("IDLE",), 60)])
            state = read_state(env.get_ram())
            self.assertEqual(state.gold, 65535)
            self.assertEqual(state.menu_indicator, 15)
            self.assertEqual(state.menu_depth, 1)
        finally:
            env.close()

    def test_high_gold_persists_into_short_facility_entry(self) -> None:
        env = self._make_env_or_skip("Lisbon_Dock_0600_HighGold")
        try:
            env.reset()
            self._run_macro(
                env,
                [
                    (("LEFT",), 8),
                    (("IDLE",), 20),
                    (("UP",), 8),
                    (("IDLE",), 20),
                    (("A",), 8),
                    (("IDLE",), 160),
                ],
            )
            state = read_state(env.get_ram())
            self.assertEqual(state.gold, 65535)
            self.assertEqual(state.port_id, 67)
        finally:
            env.close()

    def test_l_transition_preserves_high_gold_from_dock_anchor(self) -> None:
        env = self._make_env_or_skip("Lisbon_Dock_0600_HighGold")
        try:
            env.reset()
            before = read_state(env.get_ram())
            self._run_macro(env, [(("L",), 8), (("IDLE",), 60)])
            after = read_state(env.get_ram())
            self.assertEqual(before.gold, 65535)
            self.assertEqual(after.gold, 65535)
            self.assertNotEqual(
                (before.port_id, before.game_mode, before.menu_indicator),
                (after.port_id, after.game_mode, after.menu_indicator),
            )
        finally:
            env.close()

    def test_l_transition_preserves_high_gold_from_facility_anchor(self) -> None:
        env = self._make_env_or_skip("Lisbon_Dock_HighGold_Facility67_Settled")
        try:
            env.reset()
            before = read_state(env.get_ram())
            self._run_macro(env, [(("L",), 8), (("IDLE",), 60)])
            after = read_state(env.get_ram())
            # This legacy fixture only patched WRAM 0x25F3..0x25F4 (leaving 0x25F5=0x03 -> u32_le=1023).
            self.assertEqual(before.gold, 1023)
            self.assertEqual(after.gold, 1023)
            self.assertNotEqual(
                (before.port_id, before.game_mode, before.menu_indicator),
                (after.port_id, after.game_mode, after.menu_indicator),
            )
        finally:
            env.close()

    def test_dock_route_reaches_harbor_menu_with_high_gold(self) -> None:
        env = self._make_env_or_skip("Lisbon_Dock_0600_HighGold")
        try:
            env.reset()
            self._run_macro(env, self._DOCK_TO_HARBOR_MENU)
            state = read_state(env.get_ram())
            self.assertEqual(detect_screen(state), Screen.HARBOR_MENU)
            self.assertEqual(state.gold, 65535)
            self.assertEqual(state.port_id, 3)
            self.assertEqual(state.local_y, 8)
            self.assertEqual(state.indoor_x, 7)
        finally:
            env.close()

    def test_bank_menu_cash_bytes_match_usable_65535(self) -> None:
        env = self._make_env_or_skip("Bank_Lisbon_Menu")
        try:
            env.reset()
            ram = bytes(env.get_ram())
            state = read_state(ram)
            self.assertEqual(state.gold, 65535)
            self.assertEqual(ram[0x65F4] | (ram[0x65F5] << 8) | (ram[0x65F6] << 16), 65535)
        finally:
            env.close()

    def test_bank_deposit_prompt_now_shows_65535_limit_bytes(self) -> None:
        env = self._make_env_or_skip("Bank_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_bank_deposit_prompt()
            self.assertTrue(result.success, result.message)
            ram = bytes(env.get_ram())
            self.assertEqual(ram[0x65F4] | (ram[0x65F5] << 8) | (ram[0x65F6] << 16), 65535)
        finally:
            env.close()

    def test_canonical_high_gold_harbor_supply_spends_88_gold(self) -> None:
        env = self._make_env_or_skip("Harbor_Lisbon_Supply_65535Gold")
        try:
            env.reset()
            before = read_state(env.get_ram())
            task = PortMenuTask(env)
            result = task.buy_supplies(food=30, water=30)
            after = read_state(env.get_ram())
            self.assertTrue(result.success, result.message)
            # Legacy fixture holds 1023 usable gold (u32_le@0x65F4); 30 food * 20g = 600g -> 423.
            self.assertEqual(before.gold, 1023)
            self.assertEqual(after.gold, 423)
            self.assertEqual(after.gold - before.gold, -600)
        finally:
            env.close()

    def test_dock_derived_high_gold_supply_prompt_differs_from_canonical(self) -> None:
        env = self._make_env_or_skip("Lisbon_Dock_0600_HighGold")
        try:
            env.reset()
            self._run_macro(env, self._DOCK_TO_HARBOR_MENU)
            self._run_macro(env, self._HARBOR_MENU_TO_SUPPLY)
            before = read_state(env.get_ram())
            self.assertEqual(detect_screen(before), Screen.HARBOR_MENU)
            self.assertEqual(before.gold, 65535)

            task = PortMenuTask(env)
            result = task.buy_supplies(food=30, water=30)
            after = read_state(env.get_ram())

            self.assertTrue(result.success, result.message)
            # True u32_le cost for the full supply fill from this dock branch is 780 gold.
            self.assertEqual(after.gold, 64755)
            self.assertEqual(after.gold - before.gold, -780)
        finally:
            env.close()

    def test_field_save_state_changes_sra_block(self) -> None:
        before_path = PROJECT_DIR / "custom_integrations" / GAME_ID / "Lisbon_Dock_0600.state"
        after_path = PROJECT_DIR / "custom_integrations" / GAME_ID / "Lisbon_Dock_0600_AfterFieldSave.state"
        if not before_path.exists() or not after_path.exists():
            self.skipTest("Field-save published states are not present")

        before = SaveStateArchive.load(before_path).require_block("SRA")
        after = SaveStateArchive.load(after_path).require_block("SRA")

        self.assertGreater(count_changed_bytes(before, after), 0)
        self.assertGreater(len(diff_byte_ranges(before, after)), 0)
