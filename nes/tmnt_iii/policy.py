"""WRAM-aware reactive combat policy for TMNT III: The Manhattan Project (NES).

Fast (<30 us/frame), stateless, picklable Branch-0 policy for ``policy_beam_search``
across all 15 internal scenes (0..14), exploiting legal TMNT III mechanics:
- ``Down + B`` ("Jab & Toss"): 1-hit instant kill on Foot Soldiers and Mousers.
- ``A -> A+B`` Special Move: full invulnerability (``0x04FF = 255``), 8 HP cost,
  and **0 HP cost (free, cannot kill)** at the final bar (``0x04F1 <= 7``).
- Stage-specific handlers for Ocean Surfboard (scene 1), Elevator (scene 10),
  and Tokka's anti-air shield & electric billboard (scene 11).
"""

from __future__ import annotations

from typing import Any

from tmnt_iii.ram import (
    ADDR_GAME_MODE,
    ADDR_HEALTH,
    ADDR_P1_IFRAMES,
    ADDR_PLAYER_STATE,
    ADDR_SCENE,
    ADDR_SCREEN_LOCK,
    ENEMY_FLAGS_BASE,
    ENEMY_HP_BASE,
    ENTITY_X_BASE,
    ENTITY_Y_BASE,
    SCENE_SAFE_Y,
    find_boss,
    is_player_dying,
    read_entities,
    read_player_pos,
)

# NES 9-button bitmask constants matching retro_harness.search (_row_to_mask):
# [B, NULL, SELECT, START, UP, DOWN, LEFT, RIGHT, A]
MASK_B = 1 << 0
MASK_SELECT = 1 << 2
MASK_START = 1 << 3
MASK_UP = 1 << 4
MASK_DOWN = 1 << 5
MASK_LEFT = 1 << 6
MASK_RIGHT = 1 << 7
MASK_A = 1 << 8


def _clamp(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def _throw_mask(dx: int, phase: int) -> int:
    """``Down + B`` Jab & Toss: 1-hit kill on Foot Soldiers and Mousers (0 HP cost)."""
    hdir = MASK_RIGHT if dx >= 0 else MASK_LEFT
    p = phase % 12
    if p < 2:
        return hdir
    if p < 5:
        return MASK_DOWN | MASK_B
    return 0


def _jab_mask(dx: int, phase: int) -> int:
    """Rising-edge neutral ``B`` weapon strike (0 HP cost, 3 dmg, long reach with Don)."""
    hdir = MASK_RIGHT if dx >= 0 else MASK_LEFT
    p = phase % 10
    if p < 2:
        return hdir
    if p < 5:
        return MASK_B
    return 0


def _special_mask(dx: int, phase: int) -> int:
    """``A -> A+B`` Special Move (2f dir+A -> 3f dir+A+B; iframes=255, FREE at hp_raw==0)."""
    hdir = MASK_RIGHT if dx >= 0 else MASK_LEFT
    p = phase % 16
    if p < 2:
        return hdir
    if p < 4:
        return hdir | MASK_A
    if p < 7:
        return hdir | MASK_A | MASK_B
    return hdir if p < 12 else 0


def _jump_kick_mask(dx: int, phase: int) -> int:
    """Rising-edge jump-kick (A -> B + horizontal dir) for airborne enemies."""
    hdir = MASK_RIGHT if dx >= 0 else MASK_LEFT
    p = phase % 16
    if p < 3:
        return hdir | MASK_A
    if p < 7:
        return hdir
    if p < 11:
        return hdir | MASK_B
    return hdir


def _move_toward(px: int, py: int, tx: int, ty: int, tol_x: int = 4, tol_y: int = 3) -> int:
    mask = 0
    if tx > px + tol_x:
        mask |= MASK_RIGHT
    elif tx < px - tol_x:
        mask |= MASK_LEFT
    if ty > py + tol_y:
        mask |= MASK_DOWN
    elif ty < py - tol_y:
        mask |= MASK_UP
    return mask


def _surfboard_policy(
    ram: bytes | memoryview, frame: int, px: int, py: int, pz: int, y_min: int, y_max: int
) -> int:
    """Scene 1 (Ocean Surfboard auto-scroller): dodge mines, clear surfing Foot Soldiers."""
    y_mid = (y_min + y_max) // 2

    # 1. Check indestructible sea mines/hazards (flags & 0x80 or hp == 253) in slots 1..8
    for s in range(1, 9):
        ehp = int(ram[ENEMY_HP_BASE + s])
        efl = int(ram[ENEMY_FLAGS_BASE + s])
        if ehp == 253 or ((efl & 0x80) != 0 and ehp > 100):
            hx = int(ram[ENTITY_X_BASE + s + 1])
            hy = int(ram[ENTITY_Y_BASE + s + 1])
            dx = hx - px
            dy = hy - py
            if -8 <= dx <= 48 and abs(dy) <= 14:
                # Dodge vertically away from mine lane, or jump over if close!
                evade_y = MASK_UP if py >= hy and py > y_min + 10 else MASK_DOWN
                if 0 <= dx <= 28 and abs(dy) <= 10:
                    return evade_y | MASK_A
                return evade_y

    # 2. Attack nearby surfing Foot Soldiers (both left AND right!)
    entities = read_entities(ram)
    near = [e for e in entities if 6 <= e.x <= 250]
    if near:
        tgt = min(near, key=lambda e: abs(e.x - px) + 2.0 * abs(e.y - py))
        dx = tgt.x - px
        ty = _clamp(tgt.y, y_min, y_max)
        dy = ty - py
        if abs(dy) <= 10 and abs(dx) <= (48 if (tgt.z - pz) > 14 else 40):
            if (tgt.z - pz) > 12:
                return _jump_kick_mask(dx, frame)
            return _jab_mask(dx, frame)
        tx = _clamp(tgt.x - 22 if px <= tgt.x else tgt.x + 22, 24, 232)
        return _move_toward(px, py, tx, ty, tol_x=2, tol_y=2)

    # 3. Hold safe left-mid ocean position
    return _move_toward(px, py, 84, y_mid, tol_x=10, tol_y=8)


def reactive_policy(
    ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None
) -> int:
    """Full-game WRAM-aware reactive beat-'em-up policy returning a NES 9-bit mask."""
    if int(ram[ADDR_GAME_MODE]) != 14 or is_player_dying(ram):
        return 0

    # Grabbed by Mousers / frozen / stunned (player state 136..148): mash L/R+A/B to break free!
    p_state = int(ram[ADDR_PLAYER_STATE])
    if 136 <= p_state <= 148:
        return (MASK_LEFT | MASK_B) if (frame % 4) < 2 else (MASK_RIGHT | MASK_A)

    scene = int(ram[ADDR_SCENE])
    px, py, pz = read_player_pos(ram)
    hp_raw = int(ram[ADDR_HEALTH])  # 127 = full, 0 = final bar (FREE special!)
    free_special = hp_raw <= 7
    y_min, y_max = SCENE_SAFE_Y.get(scene, (112, 184))
    y_mid = (y_min + y_max) // 2

    # Scene 1: Ocean Surfboard auto-scroller.
    if scene == 1:
        return _surfboard_policy(ram, frame, px, py, pz, y_min, y_max)

    # Boss combat mode (slot 8 active boss: distinguish from regular <=10 HP Foot Soldiers in slot 8!).
    boss = find_boss(ram, min_hp=12)
    if boss is None and ctx is not None and ctx.get("in_boss_fight"):
        boss = find_boss(ram, min_hp=1)
    if boss is not None:
        # 1. Clear nearby small non-boss minions (e.g., Mother Mouser's Mousers, hp <= 8) with Down+B throw!
        minions = [
            e
            for e in read_entities(ram)
            if e.slot != boss.slot
            and e.hp <= 8
            and 8 <= e.x <= 248
            and abs(e.x - px) <= 44
            and abs(e.y - py) <= 22
        ]
        if minions:
            m = min(minions, key=lambda e: abs(e.x - px) + 1.5 * abs(e.y - py))
            dx = m.x - px
            ty = _clamp(m.y, y_min, y_max)
            dy = ty - py
            if abs(dy) <= 8 and abs(dx) <= 34:
                return _throw_mask(dx, frame)
            tx = _clamp(m.x - 22 if px <= m.x else m.x + 22, 18, 238)
            return _move_toward(px, py, tx, ty)

        # If boss is off-screen / burrowed (e.g., Dirtbag), weave vertically in mid-arena
        if boss.x < 8 or boss.x > 248:
            target_y = y_min + 12 if (frame // 24) % 2 == 0 else y_max - 12
            return _move_toward(px, py, 128, target_y, tol_x=16, tol_y=6)

        bx = _clamp(boss.x, 16, 240)
        by = _clamp(boss.y, y_min, y_max)
        dx = bx - px
        dy = by - py

        # Tokka (scene 11): shield blocks jump-kicks & top billboard is electrified (keep y >= 118)
        is_tokka = scene == 11
        late_boss = scene in (9, 11, 13, 14)
        want_special = (
            free_special
            or (ctx is not None and ctx.get("boss_style") == "special")
            or (late_boss and hp_raw >= 32)
        )

        # Strike band: unleash Free Special / Special / Grounded B!
        if abs(dy) <= 10 and 8 <= abs(dx) <= 44:
            if want_special:
                return _special_mask(dx, frame)
            if not is_tokka and (boss.z - pz) > 16:
                return _jump_kick_mask(dx, frame)
            # Grounded jab or special bursts (never jump-kick Tokka!)
            if abs(dx) <= 36:
                return _jab_mask(dx, frame)
            return _special_mask(dx, frame) if hp_raw >= 40 else _move_toward(px, py, bx, by)

        # Far approach: offset vertically from boss lane to dodge beams/shotguns/charges/fireballs!
        if abs(dx) > 54:
            # Stay below Super Shredder (scene 14) or away from top billboard (scene 11)
            if is_tokka:
                target_y = _clamp(by + 24 if by < y_max - 20 else by - 24, max(y_min, 122), y_max)
            else:
                target_y = _clamp(by + 24 if by <= y_mid else by - 24, y_min, y_max)
            mask = MASK_RIGHT if dx > 0 else MASK_LEFT
            if target_y > py + 4:
                mask |= MASK_DOWN
            elif target_y < py - 4:
                mask |= MASK_UP
            return mask

        # Close flank positioning (~28px left or right of boss)
        tx = _clamp(bx - 28 if px <= bx else bx + 28, 20, 236)
        ty = max(by, 120) if is_tokka else by
        return _move_toward(px, py, tx, ty)

    # Normal wave combat (Foot Soldiers, Mousers, Stone Warriors, etc.).
    entities = read_entities(ram)
    if entities:
        on_screen = [e for e in entities if 6 <= e.x <= 250]
        pool = on_screen if on_screen else entities
        # Prefer real enemies (hp >= 2) over 1-HP bullets/projectiles if present
        real = [e for e in pool if e.hp >= 2]
        if real:
            pool = real
        tgt = min(pool, key=lambda e: abs(e.x - px) + 2.2 * abs(e.y - py))
        ex = _clamp(tgt.x, 12, 244)
        ey = _clamp(tgt.y, y_min, y_max)
        dx = ex - px
        dy = ey - py

        # Crowded check: if >=2 enemies are right on top of us and special is free, spin!
        crowded = sum(1 for e in on_screen if abs(e.x - px) <= 34 and abs(e.y - py) <= 16)
        if abs(dy) <= 10 and abs(dx) <= (48 if (tgt.z - pz) > 14 else 40):
            if free_special and crowded >= 2:
                return _special_mask(dx, frame)
            if (tgt.z - pz) > 14:
                return _jump_kick_mask(dx, frame)
            # Down+B throw is a 1-hit instant kill on Foot Soldiers and Mousers (hp <= 4).
            if tgt.hp <= 4:
                return _throw_mask(dx, frame)
            # Heavy enemies (Stone Warriors hp=7): A->A+B special 1-shots them through gunfire
            # with full iframes! Use special if healthy/free, else grounded B jab.
            if free_special or hp_raw >= 56:
                return _special_mask(dx, frame)
            return _jab_mask(dx, frame)

        # Diagonal off-axis approach against ranged heavy enemies (Stone Warriors, hp >= 5)
        if tgt.hp >= 5 and abs(dx) > 48:
            target_y = _clamp(ey + 22 if ey <= y_mid else ey - 22, y_min, y_max)
            mask = MASK_RIGHT if dx > 0 else MASK_LEFT
            if target_y > py + 4:
                mask |= MASK_DOWN
            elif target_y < py - 4:
                mask |= MASK_UP
            return mask

        tx = _clamp(ex - 24 if px <= ex else ex + 24, 18, 238)
        return _move_toward(px, py, tx, ey)

    # No active enemies:
    # Scene 10 (Skyscraper Elevator) & Scene 9/14 arenas: stay centered on platform.
    if scene in (9, 10, 14):
        return _move_toward(px, py, 128, y_mid, tol_x=14, tol_y=8)

    # Standard scrolling scenes: walk RIGHT inside safe walkable Y band.
    # Note: bit 7 (0x80) of 0x0078 is combat wave lock; bit 1 (0x02) is UP-RIGHT diagonal scroll!
    lock_byte = int(ram[ADDR_SCREEN_LOCK])
    locked = (lock_byte & 0x80) != 0
    diag_up = (lock_byte & 0x02) != 0 and not locked

    if diag_up:
        # On diagonal UP-RIGHT ramps (e.g., Scene 6 Upper Sewer), hold UP+RIGHT cleanly!
        # If stuck in sewer water below the ramp (pz == 0, py > 144), jump UP+LEFT onto ledge.
        if scene == 6 and pz == 0 and py > 144:
            return MASK_UP | MASK_LEFT | (MASK_A if (frame % 16) < 4 else 0)
        return MASK_UP | MASK_RIGHT

    mask = 0
    if locked and px > 190:
        mask |= MASK_LEFT
    elif locked and px < 70:
        mask |= MASK_RIGHT
    else:
        mask |= MASK_RIGHT

    # Keep Y safely inside walkable lane
    if scene == 3:
        if py > 138:
            mask |= MASK_UP
        elif py < 126:
            mask |= MASK_DOWN
    elif scene == 6:
        # Stay on the upper dry sewer walkway (avoid purple water at py > 142)
        if py > 134:
            mask |= MASK_UP
        elif py < 108:
            mask |= MASK_DOWN
    else:
        if py > y_max - 8:
            mask |= MASK_UP
        elif py < y_min + 8:
            mask |= MASK_DOWN
    return mask
