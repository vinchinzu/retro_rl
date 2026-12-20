"""Data-driven palace, cave, and boss runners for Zelda II (NES)."""

from __future__ import annotations

from zelda_ii.checkpoints import TapeRecorder, save_checkpoint
from zelda_ii.overworld import walk_overworld
from zelda_ii.ram import (
    ADDR_ITEM_CANDLE,
    ADDR_KEYS,
    ADDR_PAUSE_MENU,
    read_entities,
    read_snapshot,
)
from zelda_ii.sidescroll import (
    cast_spell,
    close_pause_menu,
    collect_pickup,
    ride_elevator,
    smart_walk,
    solve_boss,
    wait_transition,
)


def place_crystal_and_exit_palace(
    rec: TapeRecorder,
    *,
    max_frames: int = 3200,
) -> bool:
    """Wait for boss key drop, grab it with D+B, unlock statue door, place crystal, accept level-up, exit to OW."""
    s0 = read_snapshot(rec.read_ram())
    start_crystals = s0.crystals_remaining

    # Wait up to 600f for boss death animation, any mid-boss EXP level-up, & Boss Key (type 1) to land
    key_x: int | None = None
    for f in range(600):
        ram = rec.read_ram()
        s = read_snapshot(ram)
        if s.in_dialogue:
            if f % 20 == 0:
                rec.step_chord("ST", 2)
            else:
                rec.idle(1)
            continue
        ks = [e for e in read_entities(ram) if e.entity_type == 1 and e.y >= 160]
        if ks:
            key_x = ks[0].world_x
            break
        rec.idle(1)

    if key_x is not None and read_snapshot(rec.read_ram()).keys == 0:
        for _ in range(280):
            s = read_snapshot(rec.read_ram())
            if s.keys > 0:
                break
            if s.world_x > key_x + 10:
                rec.step_chord("L", 1)
            elif s.world_x < key_x - 10:
                rec.step_chord("R", 1)
            else:
                rec.step_chord("D+B", 2)
                rec.idle(6)

    last_wx = -1
    stuck = 0
    for f in range(max_frames):
        ram = rec.read_ram()
        s = read_snapshot(ram)
        if s.overworld:
            rec.idle(10)
            return s.crystals_remaining < start_crystals
        if s.dead:
            return False
        if s.in_transition or not s.side_scroll or s.player_y == 0:
            rec.idle(1)
            continue

        if s.crystals_remaining < start_crystals:
            # Level-up screen ($074C != 0): START confirms! Otherwise walk R out of palace.
            if s.in_dialogue:
                if f % 20 == 0:
                    rec.step_chord("ST", 2)
                else:
                    rec.idle(1)
            else:
                rec.step_chord("R", 1)
        else:
            if s.world_x == last_wx:
                stuck += 1
            else:
                stuck = 0
                last_wx = s.world_x
            if stuck > 10 and s.grounded:
                rec.step_chord("R+A", 12)
                stuck = 0
            else:
                rec.step_chord("R", 1)

    return read_snapshot(rec.read_ram()).overworld


def run_parapa_palace(rec: TapeRecorder) -> bool:
    """From Rauru OW (46, 54) -> Parapa Cave -> Palace 1 (Candle + Horsehead + Crystal 1)."""
    # 1. Parapa Cave
    if not walk_overworld(rec, (55, 46), expect_enter=True):
        return False
    wait_transition(rec)
    cast_spell(rec, 0)  # Shield
    if not smart_walk(rec, "L", max_hp_loss=0):
        return False

    # 2. Walk across Parapa Desert -> Palace 1 (62, 32)
    if not walk_overworld(rec, (62, 32), expect_enter=True):
        return False
    wait_transition(rec)

    # 3. Room 0 --D--> 4 --L--> 3 (Key 1)
    if not ride_elevator(rec, None, "D", floors=1, land_y=160):
        return False
    if not smart_walk(rec, "L", max_hp_loss=0):
        return False
    if not collect_pickup(rec, "L", ram_addr=ADDR_KEYS, max_hp_loss=0):
        return False

    # 4. 3 --R--> 4 --R--> 5 (Door 1) --R--> 6 --R--> 7 --U--> 1 --R--> 2 (Key 2)
    for loss in (0, 0, 16, 16):
        if not smart_walk(rec, "R", max_hp_loss=loss):
            return False
    if not ride_elevator(rec, None, "U", floors=1, land_y=160):
        return False
    if not smart_walk(rec, "R", max_hp_loss=0):
        return False
    if not collect_pickup(rec, "R", ram_addr=ADDR_KEYS, max_hp_loss=0):
        return False

    # 5. 2 --L--> 1 --D--> 7 --L--> 6 --D--> 10 --L--> 9 --L--> 8 (Candle!)
    if not smart_walk(rec, "L", max_hp_loss=0):
        return False
    if not ride_elevator(rec, None, "D", floors=1, land_y=160):
        return False
    if not smart_walk(rec, "L", max_hp_loss=16):
        return False
    if not ride_elevator(rec, None, "D", floors=1, land_y=160):
        return False
    if not smart_walk(rec, "L", max_hp_loss=16):
        return False
    if not smart_walk(rec, "L", max_hp_loss=16):
        return False
    if not collect_pickup(rec, "L", ram_addr=ADDR_ITEM_CANDLE, max_hp_loss=16):
        return False
    # Wait out item fanfare freeze (~120f)
    rec.idle(110)

    # 6. 8 --R--> 9 --R--> 10 --U--> 6 --R--> 7 --D--> 11 --R--> 12 --R--> 13 (Horsehead!)
    if not smart_walk(rec, "R", max_hp_loss=16):
        return False
    if not smart_walk(rec, "R", max_hp_loss=16):
        return False
    if not ride_elevator(rec, None, "U", floors=1, land_y=160):
        return False
    if not smart_walk(rec, "R", max_hp_loss=16):
        return False
    if not ride_elevator(rec, None, "D", floors=1, land_y=160):
        return False
    if not smart_walk(rec, "R", max_hp_loss=16):
        return False
    if not smart_walk(rec, "R", max_hp_loss=16):
        return False

    # 7. Horsehead Boss!
    cast_spell(rec, 0)  # Shield if enough magic
    if not solve_boss(rec, style="jump_slash", max_wall_s=25.0):
        return False

    # 8. Grab boss key if dropped, walk right into Statue room, place Crystal 1!
    return place_crystal_and_exit_palace(rec)


def _eval_boss_phase(
    ram: bytes, frame: int, ctx: dict
) -> tuple[float, tuple, bool, bool]:
    s = read_snapshot(ram)
    if s.dead or s.lives < ctx["start_lives"] or (s.side_scroll and s.health < ctx.get("min_hp", 1)):
        return -5000.0, ("dead",), False, True
    if s.area != ctx["start_area"]:
        return 10000.0 + s.health * 10.0, ("cleared_area",), True, False
    if s.in_transition or not s.side_scroll or s.player_y == 0:
        return 2000.0, ("trans",), False, False

    boss_type = ctx["boss_type"]
    boss_hp = 0
    boss_x = s.world_x + 40
    found_boss = False
    for e in read_entities(ram):
        if e.entity_type == boss_type and 0 < e.hp < 240:
            boss_hp += e.hp
            boss_x = e.world_x
            found_boss = True
        elif ctx.get("any_boss") and e.entity_type not in (1, 2, 19) and 16 <= e.hp < 240:
            boss_hp += e.hp
            boss_x = e.world_x
            found_boss = True

    if not found_boss and frame >= 24:
        return 10000.0 + s.health * 10.0 - frame * 0.1, ("boss_dead",), True, False
    if found_boss and boss_hp <= ctx["target_hp"]:
        return 9000.0 + s.health * 10.0 - frame * 0.05, ("phase_done", boss_hp), True, False

    dmg_done = max(0, ctx["start_boss_hp"] - boss_hp)
    dist = abs(boss_x - s.world_x)
    score = dmg_done * 150.0 + s.health * 8.0 - abs(dist - 28) * 0.4 - frame * 0.05
    bucket = (boss_hp, s.health // 16, s.world_x // 24)
    return score, bucket, False, False


def solve_boss_phase(
    rec: TapeRecorder,
    *,
    boss_type: int,
    target_hp: int = 0,
    min_hp: int = 1,
    any_boss: bool = False,
    style: str = "jump_slash",
    chunk: int = 8,
    width: int = 16,
    max_steps: int = 320,
    max_wall_s: float = 35.0,
    stall_steps: int = 100,
) -> bool:
    """Drive boss ``boss_type`` HP down to ``<= target_hp`` (or defeat if 0)."""
    from zelda_ii.sidescroll import BOSS_CHORDS, _boss_policy, solve_sidescroll_beam

    ram = rec.read_ram()
    s0 = read_snapshot(ram)
    boss_hp = sum(e.hp for e in read_entities(ram) if e.entity_type == boss_type and 0 < e.hp < 240)
    if boss_hp == 0:
        return True
    ctx = {
        "start_area": s0.area,
        "start_lives": s0.lives,
        "boss_type": boss_type,
        "any_boss": any_boss,
        "start_boss_hp": boss_hp,
        "target_hp": target_hp,
        "min_hp": min_hp,
        "style": style,
    }
    res = solve_sidescroll_beam(
        rec,
        _boss_policy,
        _eval_boss_phase,
        BOSS_CHORDS,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        max_wall_s=max_wall_s,
        stall_steps=stall_steps,
        user_ctx=ctx,
        dedup_addrs=(0x0561, 0x003B, 0x004D, 0x0029, 0x0774, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7),
    )
    return bool(res.found)


def smash_brick_wall(rec: TapeRecorder, direction: str = "R", *, target_x: int | None = None, max_iter: int = 20) -> bool:
    """Break vertical Handy Glove brick walls alternating standing and crouching swings."""
    d = "R" if direction.upper().startswith("R") else "L"
    for _ in range(max_iter):
        s = read_snapshot(rec.read_ram())
        if s.dead:
            return False
        if target_x is not None:
            if (d == "R" and s.world_x >= target_x) or (d == "L" and s.world_x <= target_x):
                return True
        wx0 = s.world_x
        rec.step_chord(d, 14)
        if abs(read_snapshot(rec.read_ram()).world_x - wx0) <= 2:
            rec.step_chord(f"{d}+B", 3)
            rec.idle(10)
            rec.step_chord("D", 10)
            rec.step_chord("D+B", 3)
            rec.step_chord("D", 10)
    return target_x is None
