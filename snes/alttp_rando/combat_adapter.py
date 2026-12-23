"""Variable-loadout boss readiness, Clean controller dispatch, and combat fallback.

Modeled on ``super_metroid.maprando.combat_adapter``. Strictly Clean (zero RAM
writes, zero state loads): dispatches ONLY to verified Clean controllers in
``alttp.routes.*`` (never legacy RAM-poking dev pins in ``alttp.dungeon.bosses``)
and falls back to a variable-loadout melee/hammer/bow/dodge fighter + potion
safety when randomized loadouts differ from vanilla NMG.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Callable

from alttp.routes.runtime import chord, dir_chord, steer_xy
from alttp.sprite_ids import vulnerability

# Bottle values ($F35C..$F35F): 3 = Red Potion, 5 = Blue Potion, 6 = Fairy
_HP_POTION_VALUES = frozenset({3, 5})
_HUD_CUR_ITEM = 0x0202
_BOTTLE_HUD_SLOT = 0x10


@dataclass(frozen=True)
class BossSpec:
    """Boss metadata, loadout requirements, and optional Clean route dispatcher."""

    name: str
    room_id: int
    sprite_types: tuple[int, ...]
    # Any one item-set in ``required_any`` suffices to damage/kill the boss.
    required_any: tuple[frozenset[str], ...]
    recommended_min_hp: int = 24
    # Optional Clean controller ``module.path:func_name`` in ``alttp.routes.*``.
    clean_controller: str | None = None
    controller_requires: frozenset[str] = frozenset()


@dataclass(frozen=True)
class BossReadiness:
    """Result of evaluating randomized inventory readiness for a boss."""

    ready: bool
    boss: str
    strategy: str
    missing: tuple[str, ...]
    recommended_min_hp: int


@dataclass(frozen=True)
class CombatOutcome:
    """Outcome of a boss or enemy combat execution."""

    ok: bool
    frames: int
    hp_start: int
    hp_end: int
    strategy: str
    reason: str


# All ALTTP dungeon bosses + Agahnim 1/2 + Ganon.
# Every ``clean_controller`` points strictly to 0-RAM-write ``alttp.routes.*`` code.
BOSS_SPECS: dict[str, BossSpec] = {
    "armos_knights": BossSpec(
        name="armos_knights",
        room_id=0x00C8,
        sprite_types=(0x53,),
        required_any=(
            frozenset({"sword"}),
            frozenset({"hammer"}),
            frozenset({"bow"}),
            frozenset({"fire_rod"}),
            frozenset({"ice_rod"}),
            frozenset({"somaria"}),
            frozenset({"byrna"}),
            frozenset({"bombs"}),
        ),
        recommended_min_hp=24,
        clean_controller="alttp.routes.ganons_tower.boss:fight_armos_knights_2",
        controller_requires=frozenset({"bow"}),
    ),
    "lanmolas": BossSpec(
        name="lanmolas",
        room_id=0x0033,
        sprite_types=(0x54,),
        required_any=(
            frozenset({"sword"}),
            frozenset({"hammer"}),
            frozenset({"bow"}),
            frozenset({"fire_rod"}),
            frozenset({"ice_rod"}),
            frozenset({"somaria"}),
            frozenset({"byrna"}),
        ),
        recommended_min_hp=32,
        clean_controller="alttp.routes.ganons_tower.boss:fight_lanmolas_2",
        controller_requires=frozenset({"sword"}),
    ),
    "moldorm": BossSpec(
        name="moldorm",
        room_id=0x0007,
        sprite_types=(0x09,),
        required_any=(frozenset({"sword"}), frozenset({"hammer"})),
        recommended_min_hp=32,
        clean_controller="alttp.routes.ganons_tower.boss:fight_moldorm_2",
        controller_requires=frozenset({"sword"}),
    ),
    "agahnim_1": BossSpec(
        name="agahnim_1",
        room_id=0x0020,
        sprite_types=(0x7A,),
        required_any=(frozenset({"sword"}), frozenset({"net"}), frozenset({"hammer"})),
        recommended_min_hp=40,
    ),
    "helmasaur_king": BossSpec(
        name="helmasaur_king",
        room_id=0x005A,
        sprite_types=(0x92,),
        required_any=(
            frozenset({"hammer", "sword"}),
            frozenset({"hammer", "bow"}),
            frozenset({"bombs", "sword"}),
            frozenset({"bombs", "bow"}),
        ),
        recommended_min_hp=48,
    ),
    "arrghus": BossSpec(
        name="arrghus",
        room_id=0x0006,
        sprite_types=(0x8C, 0x8D),
        required_any=(
            frozenset({"hookshot", "sword"}),
            frozenset({"hookshot", "hammer"}),
            frozenset({"hookshot", "fire_rod"}),
        ),
        recommended_min_hp=48,
    ),
    "mothula": BossSpec(
        name="mothula",
        room_id=0x0029,
        sprite_types=(0x88,),
        required_any=(
            frozenset({"sword"}),
            frozenset({"hammer"}),
            frozenset({"fire_rod"}),
            frozenset({"somaria"}),
            frozenset({"byrna"}),
        ),
        recommended_min_hp=56,
    ),
    "blind": BossSpec(
        name="blind",
        room_id=0x00AC,
        sprite_types=(0xCE,),
        required_any=(
            frozenset({"sword"}),
            frozenset({"hammer"}),
            frozenset({"somaria"}),
            frozenset({"byrna"}),
        ),
        recommended_min_hp=48,
    ),
    "kholdstare": BossSpec(
        name="kholdstare",
        room_id=0x00DE,
        sprite_types=(0xA2, 0xA3, 0xA4),
        required_any=(
            frozenset({"fire_rod", "sword"}),
            frozenset({"fire_rod", "hammer"}),
            frozenset({"bombos", "sword"}),
        ),
        recommended_min_hp=56,
        clean_controller="alttp.routes.ice_palace.boss:play_leg_17_kholdstare_to_ow75",
        controller_requires=frozenset({"fire_rod", "sword"}),
    ),
    "vitreous": BossSpec(
        name="vitreous",
        room_id=0x0090,
        sprite_types=(0xBD, 0xBE),
        required_any=(
            frozenset({"sword"}),
            frozenset({"hammer"}),
            frozenset({"bow"}),
            frozenset({"bombs"}),
        ),
        recommended_min_hp=56,
    ),
    "trinexx": BossSpec(
        name="trinexx",
        room_id=0x00A4,
        sprite_types=(0xCB, 0xCC, 0xCD),
        required_any=(
            frozenset({"fire_rod", "ice_rod", "sword"}),
            frozenset({"fire_rod", "ice_rod", "hammer"}),
        ),
        recommended_min_hp=64,
        clean_controller="alttp.routes.turtle_rock.trinexx:play_trinexx_to_ow47",
        controller_requires=frozenset({"fire_rod", "ice_rod", "sword"}),
    ),
    "agahnim_2": BossSpec(
        name="agahnim_2",
        room_id=0x000D,
        sprite_types=(0x7A,),
        required_any=(frozenset({"sword"}), frozenset({"net"}), frozenset({"hammer"})),
        recommended_min_hp=56,
        clean_controller="alttp.routes.ganons_tower.boss:fight_agahnim_2",
        controller_requires=frozenset({"sword"}),
    ),
    "ganon": BossSpec(
        name="ganon",
        room_id=0x0000,
        sprite_types=(0xD6,),
        required_any=(
            frozenset({"master_sword", "silver_arrows", "lamp"}),
            frozenset({"master_sword", "silver_arrows", "fire_rod"}),
        ),
        recommended_min_hp=64,
        clean_controller="alttp.routes.ganons_tower.boss:fight_ganon_and_credits",
        controller_requires=frozenset({"master_sword", "silver_arrows"}),
    ),
}


def _inv_has(inv: Any, token: str) -> bool:
    if inv is None:
        return False
    has_fn = getattr(inv, "has", None)
    if callable(has_fn):
        try:
            if bool(has_fn(token)):
                return True
        except Exception:
            pass
    t = token.strip().lower()
    if t == "sword":
        sw = int(getattr(inv, "sword", 0))
        return 0 < sw < 0xFF
    if t == "master_sword":
        sw = int(getattr(inv, "sword", 0))
        return 2 <= sw < 0xFF
    if t == "silver_arrows":
        if bool(getattr(inv, "silver_arrows", False)):
            return True
        return int(getattr(inv, "bow", 0)) >= 3
    if t == "bow":
        return int(getattr(inv, "bow", 0)) >= 1
    return bool(getattr(inv, t, 0))


def evaluate_boss_readiness(boss_name: str, inv: Any) -> BossReadiness:
    """Check whether randomized inventory ``inv`` can defeat ``boss_name``."""
    key = boss_name.strip().lower()
    spec = BOSS_SPECS.get(key)
    if spec is None:
        return BossReadiness(False, key, "unknown", (f"unknown_boss:{key}",), 24)
    hp = int(getattr(inv, "hp", getattr(inv, "max_hp", 24)))
    satisfied = any(all(_inv_has(inv, item) for item in combo) for combo in spec.required_any)
    if not satisfied:
        # Report smallest missing set for diagnostics.
        best_missing = min(
            (tuple(sorted(item for item in combo if not _inv_has(inv, item))) for combo in spec.required_any),
            key=len,
        )
        return BossReadiness(False, spec.name, "not_ready", best_missing, spec.recommended_min_hp)
    if spec.clean_controller and all(_inv_has(inv, item) for item in spec.controller_requires):
        strategy = f"clean_route:{spec.clean_controller}"
    else:
        strategy = "generic_variable_loadout"
    ready = hp >= min(spec.recommended_min_hp, 24)
    missing = () if ready else ("low_hp",)
    return BossReadiness(ready, spec.name, strategy, missing, spec.recommended_min_hp)


def _u16(wram: bytes | bytearray, addr: int) -> int:
    return int(wram[addr]) | (int(wram[addr + 1]) << 8)


def _active_wram_sprites(wram: bytes | bytearray) -> list[tuple[int, int, int, int, int, int]]:
    """Return ``(slot, stype, state, hp, x, y)`` for active sprite slots."""
    out: list[tuple[int, int, int, int, int, int]] = []
    for slot in range(16):
        state = int(wram[0x0DD0 + slot])
        if state == 0:
            continue
        stype = int(wram[0x0E20 + slot])
        hp = int(wram[0x0E50 + slot])
        x = int(wram[0x0D10 + slot]) | (int(wram[0x0D30 + slot]) << 8)
        y = int(wram[0x0D00 + slot]) | (int(wram[0x0D20 + slot]) << 8)
        out.append((slot, stype, state, hp, x, y))
    return out


def should_drink_potion(wram: bytes | bytearray) -> bool:
    """True when Link has a Red/Blue potion and HP is at <=1 heart or lethal-hit risk."""
    if int(wram[0x10]) == 0x12:
        return False
    bottles = tuple(int(wram[0xF35C + i]) for i in range(4))
    if not any(b in _HP_POTION_VALUES for b in bottles):
        return False
    hp = int(wram[0xF36D])
    if hp <= 8:
        return True
    mail = int(wram[0xF35B])
    mail = mail if mail in (0, 1, 2) else 0
    worst = 0
    for _slot, stype, _state, _shp, _x, _y in _active_wram_sprites(wram):
        if stype == 0:
            continue
        try:
            dmg = int(vulnerability(stype).contact_damage[mail])
        except (TypeError, ValueError):
            continue
        if dmg > worst:
            worst = dmg
    return 0 < worst >= hp


def drink_potion_if_low(session: Any) -> bool:
    """Select bottle via menu, drink Red/Blue potion, wait for refill, restore Y item."""
    wram = session.read_wram()
    if not should_drink_potion(wram):
        return False
    if int(wram[0x10]) not in (0x07, 0x09) or int(wram[0x11]) != 0:
        return False
    prev_hud = int(wram[_HUD_CUR_ITEM])
    hp0 = int(wram[0xF36D])
    session.equip(_BOTTLE_HUD_SLOT)
    if int(session.read_wram()[_HUD_CUR_ITEM]) != _BOTTLE_HUD_SLOT:
        return False
    session.step(chord("-"), reason="potion_pre")
    session.step(chord("Y"), reason="potion_drink")
    session.step(chord("-"), reason="potion_post")
    for _ in range(480):
        w = session.read_wram()
        if int(w[0x10]) == 0x12:
            return False
        if int(w[0xF36D]) > hp0 and int(w[0x10]) in (0x07, 0x09) and int(w[0x11]) == 0:
            break
        session.step(chord("-"), reason="potion_refill")
    if prev_hud and prev_hud != _BOTTLE_HUD_SLOT:
        session.equip(prev_hud)
    return int(session.read_wram()[0xF36D]) > hp0


def fight_nearby_enemies(
    session: Any,
    *,
    radius: int = 56,
    max_frames: int = 600,
    sprite_types: tuple[int, ...] | None = None,
    stop_when: Callable[[bytes | bytearray], bool] | None = None,
) -> CombatOutcome:
    """Variable-loadout local combat (Sword, Hammer, or dodge if swordless)."""
    f0 = session.frame_count
    w0 = session.read_wram()
    hp0 = int(w0[0xF36D])
    want = frozenset(sprite_types) if sprite_types is not None else None
    sw = int(w0[0xF359])
    has_sword = 0 < sw < 0xFF
    has_hammer = int(w0[0xF34B]) >= 1
    strategy = "sword" if has_sword else ("hammer" if has_hammer else "swordless_dodge")
    if strategy == "hammer":
        session.equip(12)  # HUD slot 0x0C = Hammer

    cd = 0
    for _ in range(max_frames):
        w = session.read_wram()
        mode, sub, hp = int(w[0x10]), int(w[0x11]), int(w[0xF36D])
        if mode == 0x12 or hp <= 0:
            return CombatOutcome(False, session.frame_count - f0, hp0, hp, strategy, "Link died")
        if stop_when is not None and stop_when(w):
            return CombatOutcome(True, session.frame_count - f0, hp0, hp, strategy, "stop_when")
        if should_drink_potion(w):
            drink_potion_if_low(session)
            continue
        if mode not in (0x07, 0x09) or sub != 0:
            session.step(chord("-"), reason="combat_wait")
            continue
        lx, ly = _u16(w, 0x22), _u16(w, 0x20)
        foes = [
            (slot, stype, shp, sx, sy)
            for slot, stype, state, shp, sx, sy in _active_wram_sprites(w)
            if state == 9
            and 0 < shp < 200
            and (want is None or stype in want)
            and max(abs(sx - lx), abs(sy - ly)) <= radius
        ]
        if not foes:
            return CombatOutcome(True, session.frame_count - f0, hp0, hp, strategy, "clear")
        _slot, _stype, _shp, sx, sy = min(foes, key=lambda r: abs(r[3] - lx) + abs(r[4] - ly))
        dx, dy = sx - lx, sy - ly
        cd = max(0, cd - 1)
        if strategy == "swordless_dodge":
            session.step(steer_xy(lx - sx, ly - sy, dead=1), reason="combat_dodge")
            continue
        if max(abs(dx), abs(dy)) <= 30 and cd == 0:
            session.step(chord(dir_chord(dx, dy)), reason="combat_aim")
            session.step(chord("B" if strategy == "sword" else "Y"), reason="combat_hit")
            cd = 10
        else:
            session.step(steer_xy(dx, dy, dead=3), reason="combat_chase")
    w = session.read_wram()
    return CombatOutcome(False, session.frame_count - f0, hp0, int(w[0xF36D]), strategy, "combat timeout")


def _load_clean_controller(target: str) -> Callable[[Any], Any]:
    if "alttp.dungeon.bosses" in target:
        raise ValueError(f"Refusing non-clean legacy boss controller {target!r}")
    mod_name, fn_name = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise TypeError(f"{target!r} is not callable")
    return fn


def fight_boss(
    session: Any,
    boss_name: str,
    *,
    max_frames: int = 3600,
) -> CombatOutcome:
    """Dispatch boss fight to Clean ``alttp.routes.*`` controller or generic fallback."""
    key = boss_name.strip().lower()
    spec = BOSS_SPECS.get(key)
    w0 = session.read_wram()
    hp0 = int(w0[0xF36D])
    f0 = session.frame_count
    if spec is None:
        return CombatOutcome(False, 0, hp0, hp0, "unknown", f"unknown boss {boss_name!r}")

    perc = session.perception()
    readiness = evaluate_boss_readiness(key, perc.inventory)
    if not readiness.ready:
        return CombatOutcome(
            False,
            0,
            hp0,
            hp0,
            readiness.strategy,
            f"not ready for {key}: missing={','.join(readiness.missing)}",
        )

    if spec.clean_controller and readiness.strategy.startswith("clean_route:"):
        try:
            fn = _load_clean_controller(spec.clean_controller)
            detail = fn(session)
            w1 = session.read_wram()
            return CombatOutcome(
                True,
                session.frame_count - f0,
                hp0,
                int(w1[0xF36D]),
                readiness.strategy,
                str(detail or "boss defeated"),
            )
        except Exception as exc:
            w1 = session.read_wram()
            return CombatOutcome(
                False,
                session.frame_count - f0,
                hp0,
                int(w1[0xF36D]),
                readiness.strategy,
                f"controller failed: {exc}",
            )

    # Generic variable-loadout fallback using live sprite targeting + potion safety.
    return fight_nearby_enemies(
        session,
        radius=256,
        max_frames=max_frames,
        sprite_types=spec.sprite_types,
    )


__all__ = [
    "BOSS_SPECS",
    "BossReadiness",
    "BossSpec",
    "CombatOutcome",
    "drink_potion_if_low",
    "evaluate_boss_readiness",
    "fight_boss",
    "fight_nearby_enemies",
    "should_drink_potion",
]
