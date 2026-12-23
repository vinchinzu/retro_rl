"""Unit and smoke tests for Battle Clash Super Scope driver and RAM helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from snes.battle_clash.ram import (
    ADDR_BOSS_PARTS_BASE,
    ADDR_CHARGE,
    ADDR_ENEMY_HP,
    ADDR_OAM_SHADOW,
    ADDR_PLAYER_HP,
    ADDR_SHOT_TIMER,
    CHARGE_FULL,
    HP_MAX,
    boss_center_from_oam,
    read_boss_parts,
    read_combat_state,
    read_oam_sprites,
)
from snes.battle_clash.solve_campaign import (
    MANIFEST_PATH,
    TAPE_PATH,
    boss_core_center,
    find_pink_bullet,
)
from snes.battle_clash.superscope_env import DEFAULT_ROM_PATH, ScopeAction, SuperScopeEnv


class _FakeEnv:
    def __init__(self, data: bytearray | None = None) -> None:
        self._buf = data if data is not None else bytearray(0x20000)
        for i in range(128):
            self._buf[ADDR_OAM_SHADOW + 4 * i + 1] = 0xEF

    @property
    def wram(self) -> memoryview:
        return memoryview(self._buf)

    def read_u8(self, addr: int) -> int:
        return self._buf[addr]

    def read_u16(self, addr: int) -> int:
        return self._buf[addr] | (self._buf[addr + 1] << 8)


def test_scope_action_roundtrip() -> None:
    act = ScopeAction(dx=-12, dy=34, trigger=1, cursor=0, turbo=1, pause=0, joypad=8)
    tup = act.to_tuple()
    assert tup == (-12, 34, 1, 0, 1, 0, 8)
    assert ScopeAction.from_tuple(tup) == act
    assert ScopeAction.from_tuple(tup[:6]) == ScopeAction(
        dx=-12, dy=34, trigger=1, cursor=0, turbo=1, pause=0, joypad=0
    )


def test_read_combat_state_and_death_wrap() -> None:
    env = _FakeEnv()
    env._buf[ADDR_PLAYER_HP] = 128
    env._buf[ADDR_ENEMY_HP] = 64
    env._buf[ADDR_CHARGE] = CHARGE_FULL
    env._buf[ADDR_SHOT_TIMER] = 26
    cs = read_combat_state(env)
    assert cs.player_hp == HP_MAX
    assert cs.enemy_hp == 64
    assert cs.charge_full is True
    assert cs.enemy_dead is False
    assert cs.player_dead is False

    # Lethal overkill wraps unsigned byte above HP_MAX (128)
    env._buf[ADDR_ENEMY_HP] = 219
    env._buf[ADDR_PLAYER_HP] = 255
    cs2 = read_combat_state(env)
    assert cs2.enemy_dead is True
    assert cs2.player_dead is True


def test_read_boss_parts_signed_le() -> None:
    import struct

    env = _FakeEnv()
    expected = [12, 12, -1, -3, 8, 4, 0, -1, 0]
    for i, val in enumerate(expected):
        env._buf[ADDR_BOSS_PARTS_BASE + 2 * i : ADDR_BOSS_PARTS_BASE + 2 * i + 2] = (
            struct.pack("<h", val)
        )
    assert read_boss_parts(env) == expected


def test_oam_readers_filter_offscreen_and_cluster_outliers() -> None:
    env = _FakeEnv()
    # 10 boss sprites near (140, 90) plus 1 stray projectile sprite at (20, 150)
    for i in range(10):
        b = ADDR_OAM_SHADOW + 4 * i
        env._buf[b] = 135 + i
        env._buf[b + 1] = 85 + (i % 5)
        env._buf[b + 2] = 0x40 + i
        env._buf[b + 3] = 0x2C
    b_out = ADDR_OAM_SHADOW + 4 * 10
    env._buf[b_out] = 20
    env._buf[b_out + 1] = 150
    env._buf[b_out + 2] = 0xFF
    env._buf[b_out + 3] = 0x20

    sprs = read_oam_sprites(env)
    assert len(sprs) == 11
    (cx, cy), n = boss_center_from_oam(env)
    assert n == 11
    assert 120 <= cx <= 145
    (core_x, core_y), _ = boss_core_center(env, (0, 0))  # type: ignore[arg-type]
    assert 136 <= core_x <= 144
    assert 84 <= core_y <= 90


def test_find_pink_bullet_detects_magenta_and_ignores_sky() -> None:
    frame = np.zeros((224, 256, 3), dtype=np.uint8)
    # Purple sky background (must NOT trigger)
    frame[40:160, 16:240] = (115, 115, 200)
    assert find_pink_bullet(frame) is None

    # Bright pink sphere centered at (180, 90)
    frame[86:94, 176:184] = (248, 88, 192)
    pos = find_pink_bullet(frame, dense_grid=True)
    assert pos is not None
    assert abs(pos[0] - 180) <= 2
    assert abs(pos[1] - 90) <= 2


@pytest.mark.skipif(not DEFAULT_ROM_PATH.exists(), reason="Battle Clash ROM missing")
def test_superscope_env_boot_and_cursor_sync() -> None:
    with SuperScopeEnv(render=True) as env:
        assert env.superscope_device_id == 260
        assert env.loads == 0
        assert env.ram_writes == 0
        env.sync_cursor()
        assert (env.cursor_x, env.cursor_y) == (0, 0)
        env.aim_step(118, 106)
        assert (env.cursor_x, env.cursor_y) == (118, 106)
        state = env.save_state()
        assert len(state) > 100_000
        frame = env.get_frame()
        assert frame.shape == (224, 256, 3)


@pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="Clean M7 manifest missing")
def test_clean_m7_manifest_is_valid() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    assert manifest["maturity"] == "M7"
    assert manifest["intervention_class"] == "clean"
    assert manifest["start_contract"] == "power_on"
    assert manifest["completion_contract"] == "full_credits"
    assert manifest["ending_confirmed"] is True
    assert manifest["loads"] == 0
    assert manifest["ram_writes"] == 0
    assert manifest["determinism_verified"] is True
    assert TAPE_PATH.exists()
