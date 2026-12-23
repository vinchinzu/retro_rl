"""Clean M7 full-game solver and deterministic tape verifier for Battle Clash.

Plays from cold power-on (0 save-state loads, 0 RAM writes) through all 9
standing-tank battles — Garam, Scarab, Lorca, Artemis, Schneider, Ivan,
Valius, Baron, and Thanatos (Form 1 & Form 2 / Anubis) — into ending credits.

Usage:
    uv run python -m snes.battle_clash.solve_campaign solve
    uv run python -m snes.battle_clash.solve_campaign verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from snes.battle_clash.ram import (
    ADDR_CHARGE,
    ADDR_ENEMY_HP,
    ADDR_PLAYER_HP,
    CHARGE_FULL,
    HP_MAX,
    read_oam_sprites,
)
from snes.battle_clash.superscope_env import ScopeAction, SuperScopeEnv

GAME_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = GAME_DIR / "recordings"
TAPE_PATH = RECORDINGS_DIR / "clean_m7_tape.npz"
MANIFEST_PATH = RECORDINGS_DIR / "clean_m7_manifest.json"
FRAMES_DIR = RECORDINGS_DIR / "m7_frames"

BOSS_NAMES = {
    1: "Garam (New York)",
    2: "Scarab (Cairo)",
    3: "Lorca (London)",
    4: "Artemis (Andes)",
    5: "Schneider (Kyoto)",
    6: "Ivan (Oceania)",
    7: "Valius (Babel)",
    8: "Baron (Moonbase Luna)",
    9: "Thanatos Form 1",
    10: "Thanatos Form 2 (Anubis)",
}

# Exact proven menu coordinates (after calibrating bull's-eye at (118, 106))
MENU_CENTER = (128, 112)
BULLSEYE_POS = (118, 106)
LEFT_BOX_POS = (70, 135)

# Per-boss reactive targeting profiles (all 100% reactive from WRAM/pixels)
EARLY_OFFSETS = [(0, -10), (0, -18), (0, 0), (-12, -10), (12, -10)]
IVAN_OFFSETS = [(0, -10), (0, -2), (-14, -12), (14, -12), (0, 8), (0, -20), (-16, 4), (16, 4)]
BARON_OFFSETS = [(-10, -10), (0, -10), (-14, -6), (0, -2)]
THANATOS_P1_OFFSETS = [(0, -10)]


@dataclass
class RecordedEnv:
    """Thin wrapper capturing exact frame-by-frame ScopeActions cleanly."""

    env: SuperScopeEnv
    actions: list[tuple[int, int, int, int, int, int, int]]

    def step(self, action: ScopeAction) -> None:
        self.env.step(action)
        self.actions.append(action.to_tuple())

    def aim_step(
        self,
        target_x: int,
        target_y: int,
        *,
        trigger: int = 0,
        cursor: int = 0,
        turbo: int = 0,
        pause: int = 0,
        joypad: int = 0,
    ) -> None:
        if not self.env._cursor_synced:
            self.sync_cursor()
        dx, dy = self.env.aim_delta(target_x, target_y)
        self.step(
            ScopeAction(
                dx=dx,
                dy=dy,
                trigger=trigger,
                cursor=cursor,
                turbo=turbo,
                pause=pause,
                joypad=joypad,
            )
        )

    def sync_cursor(self) -> None:
        act = ScopeAction(dx=-500, dy=-500)
        self.env.step(act)
        self.env.cursor_x = 0
        self.env.cursor_y = 0
        self.env._cursor_synced = True
        self.actions.append(act.to_tuple())

    def step_many(self, n: int, action: ScopeAction | None = None) -> None:
        act = action if action is not None else ScopeAction()
        for _ in range(n):
            self.step(act)


def boss_core_center(
    env: SuperScopeEnv,
    last_pos: tuple[int, int],
    *,
    min_sprites: int = 8,
) -> tuple[tuple[int, int], int]:
    """Robustly cluster visible playfield OAM sprites around the boss core."""
    sprs = read_oam_sprites(env, y_min=40, y_max=165, x_min=16, x_max=240)
    if len(sprs) < min_sprites:
        return last_pos, len(sprs)
    xs = sorted(s.x for s in sprs)
    ys = sorted(s.y for s in sprs)
    mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
    core = [s for s in sprs if abs(s.x - mx) <= 55 and abs(s.y - my) <= 55]
    if len(core) < 6:
        core = sprs
    return (
        int(round(sum(s.x for s in core) / len(core))),
        int(round(sum(s.y for s in core) / len(core))),
    ), len(sprs)


def find_pink_bullet(
    frame: np.ndarray,
    *,
    g_max: int = 160,
    r_min: int = 215,
    b_min: int = 160,
    min_px: int = 4,
    dense_grid: bool = False,
) -> tuple[int, int] | None:
    """Locate incoming pink/magenta energy spheres inside the playfield."""
    pf = frame[40:160, 16:240]
    mask = (pf[:, :, 0] > r_min) & (pf[:, :, 1] < g_max) & (pf[:, :, 2] > b_min)
    ys, xs = np.where(mask)
    if len(xs) < min_px:
        return None
    if dense_grid:
        bins = (ys // 16) * 16 + (xs // 16)
        best = int(np.bincount(bins).argmax())
        sel = bins == best
        return (int(xs[sel].mean()) + 16, int(ys[sel].mean()) + 40)
    return (int(xs.mean()) + 16, int(ys.mean()) + 40)


def boot_to_stage1(rec: RecordedEnv, *, save_frames: bool = True) -> None:
    """Navigate cold power-on -> title -> bull's-eye -> 1P Battle -> New York."""
    rec.sync_cursor()
    rec.aim_step(*MENU_CENTER)
    rec.step_many(320)
    if save_frames:
        rec.env.save_png(FRAMES_DIR / "01_title.png")

    # Title: "SHOOT SCREEN !"
    rec.step_many(5, ScopeAction(trigger=1))
    rec.step_many(300)

    # Adjust Aim: shoot bull's-eye dead center
    rec.aim_step(*BULLSEYE_POS)
    rec.step_many(5, ScopeAction(trigger=1))
    rec.step_many(200)

    # Test Aim: confirm with CURSOR button
    rec.step_many(5, ScopeAction(cursor=1))
    rec.step_many(220)

    # 1 PLAYER GAME -> BATTLE GAME -> LET'S BATTLE (New York)
    rec.aim_step(*LEFT_BOX_POS)
    for _ in range(8):
        rec.step_many(5, ScopeAction(trigger=1))
        rec.step_many(180)
        if len(read_oam_sprites(rec.env)) >= 20 and rec.env.read_u8(ADDR_ENEMY_HP) == HP_MAX:
            break

    # Advance opening Garam dialogue until live combat starts (charge rises > 0)
    for k in range(40):
        c = rec.env.read_u8(ADDR_CHARGE)
        if c >= 5:
            break
        rec.step_many(4, ScopeAction(trigger=1))
        rec.step_many(20, ScopeAction())
    if save_frames:
        rec.env.save_png(FRAMES_DIR / "02_stage1_start.png")


def solve_full_campaign(
    *,
    max_frames: int = 160_000,
    ending_tail_frames: int = 3_600,
    save_frames: bool = True,
) -> dict[str, Any]:
    """Run Battle Clash from cold power-on through Anubis KO and ending credits."""
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    with SuperScopeEnv(render=True) as env:
        rec = RecordedEnv(env=env, actions=[])
        boot_to_stage1(rec, save_frames=save_frames)

        stage_idx = 1
        in_ko = False
        ending_active = False
        ending_frames = 0
        last_pos = (128, 92)
        last_ehp = env.read_u8(ADDR_ENEMY_HP)
        last_chg = env.read_u8(ADDR_CHARGE)
        chg_stuck = 0
        cooldown = 0
        full_wait = 0
        offset_idx = 0
        check_t = 0
        last_shot_e = HP_MAX
        bullet_pos: tuple[int, int] | None = None
        boss_log: list[dict[str, Any]] = []
        stage_start_frame = env.frame_count

        def offsets_for_stage(s: int) -> list[tuple[int, int]]:
            if s <= 5:
                return EARLY_OFFSETS
            if s in (6, 7):
                return IVAN_OFFSETS
            if s == 8:
                return BARON_OFFSETS
            return THANATOS_P1_OFFSETS

        start_f = env.frame_count
        for step_i in range(max_frames - start_f):
            f = env.frame_count
            ehp = env.read_u8(ADDR_ENEMY_HP)
            php = env.read_u8(ADDR_PLAYER_HP)
            chg = env.read_u8(ADDR_CHARGE)

            if chg == last_chg and chg < CHARGE_FULL:
                chg_stuck += 1
            else:
                chg_stuck = 0
                last_chg = chg

            # Detect boss KO transition
            if (
                not in_ko
                and not ending_active
                and (1 <= last_ehp <= HP_MAX)
                and (ehp == 0 or ehp > HP_MAX)
                and chg_stuck < 150
                and (f - stage_start_frame) > 200
            ):
                in_ko = True
                entry = {
                    "stage": stage_idx,
                    "boss": BOSS_NAMES.get(stage_idx, f"Boss {stage_idx}"),
                    "ko_frame": f,
                    "player_hp": php,
                    "enemy_hp_raw": ehp,
                }
                boss_log.append(entry)
                print(
                    f"*** KO #{stage_idx:2d} {entry['boss']:25s} "
                    f"frame={f:6d} P={php:3d} E={ehp:3d}",
                    flush=True,
                )
                if save_frames:
                    env.save_png(FRAMES_DIR / f"ko_{stage_idx:02d}_f{f:06d}_P{php}.png")
                if stage_idx >= 10:
                    ending_active = True
                    ending_frames = 0

            # Detect next boss battle start (both bars reset to 128 after KO)
            if (
                in_ko
                and not ending_active
                and php == HP_MAX
                and ehp == HP_MAX
                and chg_stuck < 60
                and (f - boss_log[-1]["ko_frame"]) > 400
            ):
                stage_idx += 1
                in_ko = False
                offset_idx = 0
                check_t = 0
                cooldown = 0
                full_wait = 0
                bullet_pos = None
                last_shot_e = HP_MAX
                stage_start_frame = f
                print(
                    f"=== ENTER #{stage_idx:2d} {BOSS_NAMES.get(stage_idx, f'Boss {stage_idx}')} "
                    f"at frame={f:6d}",
                    flush=True,
                )
                if save_frames:
                    env.save_png(FRAMES_DIR / f"start_{stage_idx:02d}_f{f:06d}.png")

            last_ehp = ehp

            # Ending credits roll after Anubis / Thanatos Form 2 defeat
            if ending_active:
                ending_frames += 1
                trig = 1 if (ending_frames % 40 == 0) else 0
                rec.aim_step(*MENU_CENTER, trigger=trig)
                if save_frames and ending_frames in (600, 1200, 1800, 2400, 3000, ending_tail_frames):
                    env.save_png(FRAMES_DIR / f"ending_{ending_frames:04d}_f{env.frame_count:06d}.png")
                if ending_frames >= ending_tail_frames:
                    break
                continue

            # Failure guard
            if (php == 0 or php > HP_MAX) and chg_stuck < 120 and not in_ko and (f - stage_start_frame) > 300:
                if save_frames:
                    env.save_png(FRAMES_DIR / f"FAIL_stage{stage_idx}_f{f:06d}.png")
                raise RuntimeError(
                    f"Died on stage {stage_idx} ({BOSS_NAMES.get(stage_idx)}) "
                    f"at frame {f} with enemy_hp={ehp}"
                )

            # Rotate offset if last Energy Bolt did not decrease enemy HP
            if check_t > 0:
                check_t -= 1
                if check_t == 0 and (1 <= ehp <= HP_MAX):
                    if ehp >= last_shot_e:
                        offs = offsets_for_stage(stage_idx)
                        offset_idx = (offset_idx + 1) % len(offs)
                    last_shot_e = ehp

            # Stage-specific bullet interception (100% reactive pixel detection).
            # Never gate bullet detection on chg_stuck, because continuous bullet
            # interception holds charge at 0 for >100 frames during heavy salvos.
            in_fight_bars = (
                (not in_ko) and (1 <= ehp <= HP_MAX) and (1 <= php <= HP_MAX)
            )
            trig = 0
            turb = 0
            if in_fight_bars and (stage_idx >= 8 or chg_stuck < 100):
                if stage_idx in (6, 7):
                    if step_i % 3 == 0:
                        bullet_pos = find_pink_bullet(
                            env.get_frame(), r_min=210, g_max=110, b_min=175
                        )
                elif stage_idx in (1, 2, 3, 5):
                    bullet_pos = (
                        find_pink_bullet(
                            env.get_frame(),
                            r_min=210,
                            g_max=110,
                            b_min=175,
                            dense_grid=True,
                        )
                        if (step_i % 2 == 0)
                        else bullet_pos
                    )
                elif stage_idx == 8:
                    # Verified on exact cold-run Baron entry: pulse r>210, g<110, b>175
                    # clears Baron in 4,381 frames with 25/128 HP.
                    bullet_pos = find_pink_bullet(
                        env.get_frame(),
                        r_min=210,
                        g_max=110,
                        b_min=175,
                        dense_grid=False,
                    )
                elif stage_idx == 9:
                    bullet_pos = find_pink_bullet(
                        env.get_frame(),
                        r_min=215,
                        g_max=160,
                        b_min=160,
                        dense_grid=True,
                    )
                elif stage_idx == 4:
                    # Artemis's body is bright pink; require >350px so only
                    # incoming energy spheres trigger pulse interception.
                    if step_i % 2 == 0:
                        pf = env.get_frame()[40:160, 16:240]
                        mask = (
                            (pf[:, :, 0] > 215)
                            & (pf[:, :, 1] < 110)
                            & (pf[:, :, 2] > 175)
                        )
                        ys, xs = np.where(mask)
                        if len(xs) >= 350:
                            bullet_pos = (int(xs.mean()) + 16, int(ys.mean()) + 40)
                        else:
                            bullet_pos = None
                else:
                    bullet_pos = None
            else:
                bullet_pos = None

            in_combat = in_fight_bars and (chg_stuck < 100 or bullet_pos is not None)

            last_pos, nspr = boss_core_center(env, last_pos)
            if stage_idx in (6, 7, 9) and nspr < 8:
                last_pos = (128, 86)

            full_wait = (full_wait + 1) if (in_combat and chg >= CHARGE_FULL) else 0

            # Compute target & fire action
            if stage_idx == 10 and in_combat:
                # Anubis / Thanatos Form 2: steady center Energy Bolts
                tx, ty = 128, 86
                if cooldown > 0:
                    cooldown -= 1
                elif chg >= CHARGE_FULL:
                    trig = 1
                    cooldown = 10
            elif bullet_pos is not None and in_combat:
                tx, ty = bullet_pos
                if stage_idx in (1, 2, 3, 4, 5, 8, 9):
                    trig = 1 if (f % 2 == 0) else 0
                    turb = 0
                else:
                    trig = 1
                    turb = 1
            else:
                offs = offsets_for_stage(stage_idx)
                ox, oy = offs[offset_idx % len(offs)]
                tx = max(16, min(240, last_pos[0] + ox))
                ty = max(44, min(158, last_pos[1] + oy))
                if cooldown > 0:
                    cooldown -= 1
                elif in_combat and chg >= CHARGE_FULL and (
                    nspr >= 8 or (stage_idx in (6, 7, 9) and full_wait >= 12)
                ):
                    trig = 1
                    cooldown = 10
                    check_t = 40
                    last_shot_e = ehp
                    full_wait = 0
                elif (in_ko or chg_stuck > 120) and (
                    (f % 30 == 0) if stage_idx >= 8 else (step_i % 45 == 0)
                ):
                    tx, ty = MENU_CENTER
                    trig = 1

            rec.aim_step(tx, ty, trigger=trig, turbo=turb)

            if step_i % 6000 == 0:
                print(
                    f"TICK f={f:6d} stg={stage_idx:2d} in_ko={int(in_ko)} "
                    f"P={php:3d} E={ehp:3d} chg={chg:2d} nspr={nspr:3d}",
                    flush=True,
                )

        if not ending_active:
            raise RuntimeError(
                f"Did not reach ending credits within {max_frames} frames "
                f"(stage={stage_idx}, kos={len(boss_log)})"
            )

        final_wram_sha = env.wram_sha256()
        total_frames = env.frame_count
        loads = env.loads
        ram_writes = env.ram_writes

    arr = np.asarray(rec.actions, dtype=np.int16)
    np.savez_compressed(TAPE_PATH, actions=arr)
    tape_sha = hashlib.sha256(TAPE_PATH.read_bytes()).hexdigest()

    manifest = {
        "game": "battle_clash",
        "title": "Battle Clash",
        "integration": "BattleClash-Snes",
        "rom_file": "snes/battle_clash/roms/Battle Clash.smc",
        "rom_sha256": hashlib.sha256(
            (GAME_DIR / "roms" / "Battle Clash.smc").read_bytes()
        ).hexdigest(),
        "core": "retro_harness/fastcore/snes9x_fast_libretro.so",
        "controller_port_0": "SNES Joypad (device=1)",
        "controller_port_1": "SuperScope (device=260)",
        "maturity": "M7",
        "intervention_class": "clean",
        "start_contract": "power_on",
        "completion_contract": "full_credits",
        "ending_confirmed": True,
        "frames": total_frames,
        "tape_actions": int(arr.shape[0]),
        "tape_path": str(TAPE_PATH.relative_to(GAME_DIR.parents[1])),
        "tape_sha256": tape_sha,
        "loads": loads,
        "ram_writes": ram_writes,
        "wram_sha256": final_wram_sha,
        "boss_kos": boss_log,
        "determinism_verified": False,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved tape ({arr.shape[0]} frames) and manifest -> {MANIFEST_PATH}")
    return manifest


def verify_tape(*, passes: int = 2) -> dict[str, Any]:
    """Replay saved Clean M7 tape `passes` times from cold power-on."""
    if not TAPE_PATH.exists():
        raise FileNotFoundError(f"Tape not found: {TAPE_PATH}")
    actions = np.load(TAPE_PATH)["actions"]
    hashes: list[str] = []
    for p in range(passes):
        with SuperScopeEnv(render=False) as env:
            assert env.loads == 0 and env.ram_writes == 0
            for row in actions:
                env.step(
                    dx=int(row[0]),
                    dy=int(row[1]),
                    trigger=int(row[2]),
                    cursor=int(row[3]),
                    turbo=int(row[4]),
                    pause=int(row[5]),
                    joypad=int(row[6]),
                )
            h = env.wram_sha256()
            assert env.loads == 0, f"Unexpected load count: {env.loads}"
            assert env.ram_writes == 0, f"Unexpected RAM writes: {env.ram_writes}"
            hashes.append(h)
            print(
                f"VERIFY pass {p + 1}/{passes}: frames={env.frame_count} "
                f"loads={env.loads} ram_writes={env.ram_writes} wram_sha256={h}",
                flush=True,
            )
    if len(set(hashes)) != 1:
        raise RuntimeError(f"Non-deterministic WRAM hashes: {hashes}")

    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text())
        if manifest.get("wram_sha256") and manifest["wram_sha256"] != hashes[0]:
            raise RuntimeError(
                f"Replay hash {hashes[0]} != solve hash {manifest['wram_sha256']}"
            )
        manifest["determinism_verified"] = True
        manifest["determinism_passes"] = passes
        manifest["replay_wram_sha256"] = hashes[0]
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    return {"wram_sha256": hashes[0], "passes": passes, "determinism_verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Battle Clash Clean M7 solver")
    parser.add_argument("mode", choices=("solve", "verify", "both"), default="both", nargs="?")
    args = parser.parse_args()
    if args.mode in ("solve", "both"):
        solve_full_campaign()
    if args.mode in ("verify", "both"):
        verify_tape(passes=2)


if __name__ == "__main__":
    main()
