"""EarthBound (SNES) reactive battle Tactic and menu driver.

Uses live WRAM BATTLERS_TABLE and MENU_OPTIONS only. Separates special boss
and route-utility tactics (Giygas P1-P3, Ness's Nightmare, Threed Zombie Dog
poison setup, Death Warp) from standard encounter logic.
"""

from __future__ import annotations

from snes.earthbound.ram import (
    ADDR_BATTLERS_TABLE,
    BATTLER_ROW_OFF,
    BATTLER_SIZE,
    ENEMY_CAPTAIN_STRONG,
    ENEMY_FRANK,
    ENEMY_FRANKYSTEIN_MK2,
    ENEMY_GIYGAS_IDS,
    ENEMY_KRAKEN_IDS,
    ENEMY_MR_CARPAINTER,
    ENEMY_NESS_NIGHTMARE_IDS,
    ENEMY_POKEY_BOSS_IDS,
    ENEMY_STARMAN_JR,
    ENEMY_TITANIC_ANT,
    ENEMY_UW_GRIND_IDS,
    ENEMY_ZOMBIE_DOG,
    FOOD_HEAL_PRIORITY,
    ITEM_BAG_OF_DRAGONITE,
    ITEM_BIG_BOTTLE_ROCKET,
    ITEM_BOTTLE_ROCKET,
    ITEM_CROISSANT,
    ITEM_HAMBURGER,
    ITEM_HORN_OF_LIFE,
    ITEM_LUXURY_JERKY,
    ITEM_MAGICANT_BAT,
    ITEM_MAGIC_PUDDING,
    ITEM_MULTI_BOTTLE_ROCKET,
    ITEM_PSI_CARAMEL,
    ITEM_SAND_LOT_BAT,
    ITEM_SECRET_HERB,
    PSI_FREEZE_ALPHA,
    PSI_FREEZE_BETA,
    PSI_HEALING_BETA,
    PSI_HEALING_GAMMA,
    PSI_LIFEUP_ALPHA,
    PSI_LIFEUP_BETA,
    PSI_LIFEUP_GAMMA,
    PSI_LIFEUP_OMEGA,
    PSI_ROCKIN_ALPHA,
    PSI_ROCKIN_BETA,
    PSI_ROCKIN_GAMMA,
    PSI_SHIELD_ALPHA,
    PSI_SHIELD_BETA,
    WIN_ALLY_SELECT_WINDOWS,
    WIN_BATTLE_MENU,
    WIN_BATTLE_MENU_EXT,
    WIN_BATTLE_MENU_JEFF,
    WIN_INVENTORY,
    WIN_ITEM_PSI_TARGET,
    WIN_NONE,
    WIN_PSI_CATEGORIES,
    WIN_TARGET_NAME,
    WIN_TEXT_BATTLE,
    WIN_TEXT_STANDARD,
    Battler,
    MenuOption,
    MenuState,
    PartyMember,
    Snapshot,
    active_battle_char_id,
    flashing_enemy_battler,
    read_menu_state,
    u16,
)

BOSS_ENEMY_IDS = (
    ENEMY_STARMAN_JR,
    ENEMY_FRANK,
    ENEMY_FRANKYSTEIN_MK2,
    ENEMY_TITANIC_ANT,
    ENEMY_CAPTAIN_STRONG,
    ENEMY_MR_CARPAINTER,
    *ENEMY_KRAKEN_IDS,
)

_ITEM_BOMBS = (0x93, 0x94)  # Bomb, Super bomb: heavy splash damage, no PP
_LATE_PACK_ENEMY_IDS = (68, 69, 75, 185, 186, 188)
_MAGICANT_SLOW_FLEE_IDS = (17, 115, 138)  # Electro Swoosh, Care Free Bomb, Mr. Molecule

_INTENT_USERDATA: dict[str, int] = {
    "bash": 1,
    "item": 2,
    "psi": 4,
    "defend": 5,
    "run": 6,
    "pray": 7,
}


def steer_menu_button(ms: MenuState, target: MenuOption) -> tuple[str, ...]:
    """Return single directional or confirm button to move cursor to ``target``."""
    if ms.active is not None and ms.active.index == target.index:
        return ("A",)
    cur_x = ms.active.text_x if ms.active is not None else max(0, ms.cursor_x - 1)
    cur_y = ms.active.text_y if ms.active is not None else ms.cursor_y
    if target.page and ms.page and target.page != ms.page:
        return ("DOWN",) if target.page > ms.page else ("UP",)
    # Move horizontally first so sparse left columns (e.g. Overworld menu before PSI) don't bounce vertically
    if target.text_x > cur_x:
        return ("RIGHT",)
    if target.text_x < cur_x:
        return ("LEFT",)
    if target.text_y > cur_y:
        return ("DOWN",)
    if target.text_y < cur_y:
        return ("UP",)
    return ("A",)


def equipped_item_id(snap: Snapshot, char_slot: int = 0, equip_slot: int = 0) -> int:
    if char_slot >= len(snap.party):
        return 0
    member = snap.party[char_slot]
    inv_slot = member.equipment[equip_slot] if equip_slot < len(member.equipment) else 0
    if inv_slot <= 0 or inv_slot > len(member.items):
        return 0
    return member.items[inv_slot - 1]


def _best_food(member: PartyMember) -> int:
    return next((fid for fid in FOOD_HEAL_PRIORITY if fid in member.items), 0)


def _best_rocket(member: PartyMember, *, multi: bool = True) -> int:
    opts = (ITEM_MULTI_BOTTLE_ROCKET, ITEM_BIG_BOTTLE_ROCKET, ITEM_BOTTLE_ROCKET) if multi else (ITEM_BIG_BOTTLE_ROCKET, ITEM_BOTTLE_ROCKET)
    return next((rkt for rkt in opts if rkt in member.items), 0)


def _best_lifeup(member: PartyMember, *, allow_omega: bool = False, prefer_gamma: bool = True) -> int:
    pp = member.pp_target
    if allow_omega and member.level >= 70 and pp >= 24:
        return PSI_LIFEUP_OMEGA
    if prefer_gamma and member.level >= 39 and pp >= 13:
        return PSI_LIFEUP_GAMMA
    if member.level >= 20 and pp >= 8:
        return PSI_LIFEUP_BETA
    if member.level >= 2 and pp >= 5:
        return PSI_LIFEUP_ALPHA
    return 0


class BattleController:
    """Stateful per-battle Tactic and menu pulser."""

    def __init__(self) -> None:
        self._hold: tuple[str, ...] = ()
        self._hold_rem = 0
        self._cool = 0
        self.intent = "bash"
        self.item = 0
        self.psi_id = PSI_LIFEUP_ALPHA
        self.psi_cat = 2
        self.target_enemy_id = 0
        self._sub_frames = 0
        self._last_fw = WIN_NONE
        self._run_tries = 0
        self._battle_turns = 0
        self._last_menu_intent = ""
        self._turn_dispatched = False
        self._shield_up = False
        self.flee_trash = False
        self.want_poison = False
        self.want_wipe = False
        self._last_frame = 0
        self._stall_sig: tuple = ()
        self._stall_frame = 0
        self._stall_menus = 0

    def on_battle_end(self) -> None:
        self.intent = "bash"
        self._sub_frames = 0
        self._run_tries = 0
        self._battle_turns = 0
        self._last_menu_intent = ""
        self._turn_dispatched = False
        self._shield_up = False
        self.target_enemy_id = 0
        self._hold_rem = self._cool = 0
        self._last_fw = WIN_NONE
        self._stall_sig = ()

    def _stalled(self, s: Snapshot, frame: int) -> bool:
        """Failsafe: nothing has changed for many menu visits / frames, outside intentional waiting."""
        eids = {b.enemy_id for b in s.battlers if b.is_enemy and b.consciousness == 1 and b.hp > 0}
        sig = (
            tuple((b.enemy_id, b.hp) for b in s.battlers if b.is_enemy and b.consciousness == 1),
            tuple((m.hp_target, m.pp_target, tuple(m.items)) for m in s.party),
        )
        waiting = self.want_poison or self.want_wipe or s.giygas_phase != 0 or bool(eids & set(ENEMY_NESS_NIGHTMARE_IDS))
        if sig != self._stall_sig or waiting:
            self._stall_sig, self._stall_frame, self._stall_menus = sig, frame, 0
            return False
        return self._stall_menus >= 10 or frame - self._stall_frame >= 3600

    def _pulse(self, btn: tuple[str, ...], *, hold: int = 2, cool: int = 4) -> tuple[str, ...]:
        self._hold = btn
        self._hold_rem = max(0, hold - 1)
        self._cool = cool
        return btn

    def _psi(self, cat: int, psi_id: int) -> tuple[str, int]:
        self.psi_cat, self.psi_id = cat, psi_id
        return ("psi", psi_id)

    def _revive_action(self, char_id: int, member: PartyMember, *, paralyzed: bool = False) -> tuple[str, int] | None:
        if not paralyzed:
            for item_id in (ITEM_HORN_OF_LIFE, ITEM_SECRET_HERB):
                if item_id in member.items:
                    return ("item", item_id)
        min_lv = 53 if char_id == 1 else (36 if char_id == 4 else 999)
        if member.level >= min_lv and member.pp >= 20:
            return self._psi(2, PSI_HEALING_GAMMA)
        return None

    def _intent_poison_setup(
        self, s: Snapshot, char_id: int, member: PartyMember, eids: set[int]
    ) -> tuple[str, int]:
        p_cids = {cid for cid in s.party_ids[: s.party_count] if cid in (1, 2, 3, 4)}
        alive_m = [m for m in s.party if m.char_id in p_cids and m.hp > 0 and m.afflictions[0] not in (1, 2)]
        all_poisoned = bool(alive_m) and all(m.afflictions[0] in (4, 5) for m in alive_m)
        # Keep Ness safely above 68% HP against Zombie Dog bursts while waiting for poison
        if char_id == 1 and (ENEMY_ZOMBIE_DOG in eids or all_poisoned) and member.hp_target < min(120, int(member.max_hp * 0.68)):
            if member.level >= 2 and member.pp >= 5:
                return self._psi(2, PSI_LIFEUP_ALPHA)
            fid = _best_food(member)
            if fid:
                return ("item", fid)
        if all_poisoned:
            return ("run", 0) if char_id == 1 else ("defend", 0)
        if ENEMY_ZOMBIE_DOG in eids:
            return ("defend", 0)
        return ("run", 0) if char_id == 1 else ("defend", 0)

    def _intent_giygas(
        self, s: Snapshot, char_id: int, member: PartyMember, allies: list[Battler], enemies: list[Battler]
    ) -> tuple[str, int]:
        pokey = next((e for e in enemies if e.enemy_id in ENEMY_POKEY_BOSS_IDS), None)
        if pokey is not None:
            self.target_enemy_id = pokey.enemy_id
        paula_dead = any(
            not b.is_enemy and b.slot < len(s.party_ids) and s.party_ids[b.slot] == 2 and (b.consciousness == 0 or b.hp_target == 0)
            for b in s.battlers
        )
        ness_b = next(
            (b for b in s.battlers if not b.is_enemy and b.slot < len(s.party_ids) and s.party_ids[b.slot] == 1),
            None,
        )
        ness_paralyzed = ness_b is not None and ness_b.afflictions[0] == 3
        ness_strange = ness_b is not None and ness_b.afflictions[3] == 1
        ness_shield_beta = ness_b is not None and ness_b.afflictions[6] in (2, 3, 4)

        # Phase 3 (START_PRAYING .. PRAYER_8_USED, giygas_phase 4..12): Paula MUST Pray every turn
        if 4 <= s.giygas_phase <= 12:
            if char_id == 2:
                return ("pray", 0)
            if char_id == 1:
                if ness_paralyzed and member.level >= 53 and member.pp >= 20:
                    return self._psi(2, PSI_HEALING_GAMMA)
                if ness_b is not None and ness_b.hp_target < 180:
                    if not ness_paralyzed and ITEM_LUXURY_JERKY in member.items:
                        return ("item", ITEM_LUXURY_JERKY)
                    lu = _best_lifeup(member, prefer_gamma=True)
                    if lu:
                        return self._psi(2, lu)
                if not ness_paralyzed and member.pp_target < 30 and ITEM_MAGIC_PUDDING in member.items:
                    return ("item", ITEM_MAGIC_PUDDING)
                if paula_dead:
                    rev = self._revive_action(1, member, paralyzed=ness_paralyzed)
                    if rev:
                        return rev
                if ness_b is not None and ness_b.hp_target < 260:
                    if not ness_paralyzed and ITEM_LUXURY_JERKY in member.items:
                        return ("item", ITEM_LUXURY_JERKY)
                    lu = _best_lifeup(member, prefer_gamma=(ness_b.hp_target < 210))
                    if lu:
                        return self._psi(2, lu)
                if ness_strange and member.level >= 24 and member.pp >= 8 and ness_b is not None and ness_b.hp_target >= 180:
                    return self._psi(2, PSI_HEALING_BETA)
                return ("defend", 0)
            if char_id == 3:
                return self._revive_action(3, member) or ("defend", 0) if paula_dead else ("defend", 0)
            if char_id == 4:
                if paula_dead:
                    rev = self._revive_action(4, member)
                    if rev:
                        return rev
                if any(a.hp_target == 0 or a.hp_target < int(a.hp_max * 0.90) for a in allies) and member.pp >= 8:
                    return self._psi(2, PSI_LIFEUP_GAMMA if (member.level >= 46 and member.pp >= 13) else PSI_LIFEUP_BETA)
            return ("defend", 0)

        # Phase 1 (Pokey alive; Giygas reflects PSI, Shield beta reflects Pokey's physical attacks)
        if pokey is not None:
            if char_id == 3:
                rkt = _best_rocket(member)
                return ("item", rkt) if rkt else ("defend", 0)
            if char_id == 1:
                heal_ratio = 0.64 if ness_shield_beta else 0.76
                if pokey.hp <= 400:
                    heal_ratio = max(heal_ratio, 0.80)
                ness_low_p1 = ness_b is not None and ness_b.hp_max > 0 and ness_b.hp_target < int(ness_b.hp_max * heal_ratio)
                # Eat Magic Pudding before draining PP below Shield/Heal threshold (never stall at 1 PP!)
                if (
                    not ness_paralyzed
                    and member.pp_target < 25
                    and ITEM_MAGIC_PUDDING in member.items
                    and ness_b is not None
                    and ness_b.hp_target >= 240
                ):
                    return ("item", ITEM_MAGIC_PUDDING)
                if ness_low_p1:
                    prefer_gamma = not (ness_b is not None and ness_b.hp_target >= 220 and member.level >= 20 and member.pp >= 8)
                    lu = _best_lifeup(member, prefer_gamma=prefer_gamma)
                    if lu:
                        return self._psi(2, lu)
                if not ness_paralyzed and member.pp_target < 45 and ITEM_MAGIC_PUDDING in member.items:
                    return ("item", ITEM_MAGIC_PUDDING)
                if ness_paralyzed and member.level >= 53 and member.pp >= 20 and (
                    (member.pp_target < 50 and ITEM_MAGIC_PUDDING in member.items) or pokey.hp <= 300
                ):
                    return self._psi(2, PSI_HEALING_GAMMA)
                if not ness_shield_beta and member.level >= 34 and member.pp >= 25:
                    return self._psi(3, PSI_SHIELD_BETA)
                return ("defend", 0)
            if char_id == 4 and ness_b is not None and ness_b.hp_target < int(ness_b.hp_max * 0.72) and member.pp >= 8:
                return self._psi(2, PSI_LIFEUP_GAMMA if (member.level >= 46 and member.pp >= 13) else PSI_LIFEUP_BETA)
            return ("defend", 0)

        # Phase 2 (Pokey defeated, giygas_phase < 4): nuke Giygas with PSI Rockin' gamma/beta!
        ness_low = ness_b is not None and ness_b.hp_max > 0 and ness_b.hp_target < int(ness_b.hp_max * 0.72)
        if char_id == 1:
            if ness_strange and member.level >= 24 and member.pp >= 8 and ness_b is not None and ness_b.hp_target >= 220:
                return self._psi(2, PSI_HEALING_BETA)
            if ness_low:
                if not ness_paralyzed and not ness_strange and ITEM_LUXURY_JERKY in member.items:
                    return ("item", ITEM_LUXURY_JERKY)
                lu = _best_lifeup(member, prefer_gamma=True)
                if lu:
                    return self._psi(2, lu)
            if ness_paralyzed and member.level >= 53 and member.pp >= 20:
                return self._psi(2, PSI_HEALING_GAMMA)
            if ness_strange:
                return ("defend", 0)
            if not ness_paralyzed and member.pp_target < 30 and ITEM_MAGIC_PUDDING in member.items:
                return ("item", ITEM_MAGIC_PUDDING)
            if not ness_paralyzed and ITEM_BAG_OF_DRAGONITE in member.items:
                return ("item", ITEM_BAG_OF_DRAGONITE)
            # Preserve PP for Phase 3 revives (fewer needed when holding multiple Horns of Life!)
            horns = member.items.count(ITEM_HORN_OF_LIFE)
            gamma_floor = 160 if horns >= 3 else 220
            beta_floor = 115 if horns >= 3 else 170
            if member.level >= 49 and member.pp >= gamma_floor:
                return self._psi(1, PSI_ROCKIN_GAMMA)
            if member.level >= 22 and member.pp >= beta_floor:
                return self._psi(1, PSI_ROCKIN_BETA)
            return ("bash", 0)
        if char_id == 3:
            rkt = _best_rocket(member)
            return ("item", rkt) if rkt else ("defend", 0)
        if char_id == 4 and any(a.hp_target == 0 or a.hp_target < int(a.hp_max * 0.65) for a in allies) and member.pp >= 8:
            return self._psi(2, PSI_LIFEUP_GAMMA if (member.level >= 46 and member.pp >= 13) else PSI_LIFEUP_BETA)
        return ("defend", 0)

    def _intent_nightmare(
        self, ram: bytes, s: Snapshot, char_id: int, member: PartyMember, allies: list[Battler]
    ) -> tuple[str, int]:
        """Starve Ness's Nightmare's 882 PP via Defend + Lifeup, then finish with Dragonite/Bash."""
        e_pp = 0
        for b in s.battlers:
            if b.is_enemy and b.consciousness == 1 and b.enemy_id in ENEMY_NESS_NIGHTMARE_IDS:
                bb = ADDR_BATTLERS_TABLE + b.slot * BATTLER_SIZE
                e_pp = int.from_bytes(ram[bb + 23 : bb + 25], "little")
        if char_id == 1 and member.hp_target >= max(150, int(member.max_hp * 0.55)):
            if member.pp_target < 30 and ITEM_MAGIC_PUDDING in member.items:
                return ("item", ITEM_MAGIC_PUDDING)
            if member.pp_target < 20 and ITEM_PSI_CARAMEL in member.items:
                return ("item", ITEM_PSI_CARAMEL)
        if char_id == 1 and member.level >= 24 and member.pp >= 8 and (
            member.afflictions[3] == 1 or member.afflictions[2] == 2 or member.afflictions[0] in (4, 5)
        ):
            if member.hp_target >= max(50, int(member.max_hp * 0.40)):
                return self._psi(2, PSI_HEALING_BETA)
        use_beta = member.level >= 20 and member.max_hp < 420 and member.pp >= 8
        thr = (0.26 if (e_pp >= 98 and member.max_hp >= 300) else (0.36 if use_beta else 0.32)) if e_pp >= 10 else 0.50
        if any(a.hp_target == 0 or a.hp_target < max(60, int(a.hp_max * thr)) for a in allies):
            if char_id == 1:
                lu = _best_lifeup(member, prefer_gamma=not use_beta)
                if lu:
                    return self._psi(2, lu)
            fid = _best_food(member)
            if fid:
                return ("item", fid)
        if e_pp >= 10:
            return ("defend", 0)
        if ITEM_BAG_OF_DRAGONITE in member.items:
            return ("item", ITEM_BAG_OF_DRAGONITE)
        return ("bash", 0)

    def _choose_intent(self, ram: bytes, s: Snapshot) -> tuple[str, int]:
        char_id = active_battle_char_id(s)
        member = next((m for m in s.party if m.char_id == char_id), s.party[0] if s.party else None)
        if member is None:
            return ("bash", 0)

        allies = [
            b for b in s.battlers
            if not b.is_enemy and b.slot < len(s.party_ids) and s.party_ids[b.slot] in (1, 2, 3, 4)
            and b.consciousness == 1 and b.hp > 0 and b.hp_max > 0
            and ram[ADDR_BATTLERS_TABLE + b.slot * BATTLER_SIZE + 29] not in (1, 2)
        ]
        enemies = [b for b in s.battlers if b.is_enemy and b.consciousness == 1 and b.hp > 0]
        eids = {e.enemy_id for e in enemies}
        self.target_enemy_id = 0

        if self.want_wipe:
            return ("defend", 0)
        if self.want_poison:
            return self._intent_poison_setup(s, char_id, member, eids)
        if s.giygas_phase != 0 or any(e in ENEMY_GIYGAS_IDS for e in eids) or any(e in ENEMY_POKEY_BOSS_IDS for e in eids):
            return self._intent_giygas(s, char_id, member, allies, enemies)
        if any(e in ENEMY_NESS_NIGHTMARE_IDS for e in eids):
            return self._intent_nightmare(ram, s, char_id, member, allies)
        if ENEMY_STARMAN_JR in eids:
            return ("bash", 0)
        # Early Lost Underworld trip (Lv < 25): run immediately from lethal dinos before wasting a turn healing
        leader_cid = next(
            (s.party_ids[a.slot] for a in allies if a.slot < len(s.party_ids)),
            s.party_ids[0] if s.party_ids else 1,
        )
        if self.flee_trash and member.level < 25 and any(e in ENEMY_UW_GRIND_IDS for e in eids):
            return ("run", 0) if char_id == leader_cid else ("defend", 0)

        is_boss = any(e.enemy_id in BOSS_ENEMY_IDS for e in enemies) or (
            not self.flee_trash and s.battle_group >= 430 and not any(e in ENEMY_UW_GRIND_IDS for e in eids)
        )
        only_kraken = bool(enemies) and all(e.enemy_id in ENEMY_KRAKEN_IDS for e in enemies)
        has_magicant_bat = char_id == 1 and equipped_item_id(s, 0, 0) == ITEM_MAGICANT_BAT
        flying_man_alive = any(
            not b.is_enemy and b.consciousness == 1 and b.hp > 0
            and b.slot < len(s.party_ids) and s.party_ids[b.slot] > 4
            for b in s.battlers
        )
        is_magicant_enemy = any(e in (17, 44, 71, 97, 115, 133, 138, 195) for e in eids)
        burst_threat = any(e.enemy_id in (17, 44, 115, 195) for e in enemies)
        uw_grind_target = bool(
            char_id == 1
            and not is_boss
            and not self.flee_trash
            and member.level >= 49
            and member.pp >= 75
            and any(e.enemy_id in ENEMY_UW_GRIND_IDS and e.hp > 220 for e in enemies)
        )

        # Heal threshold by encounter tier
        if only_kraken:
            heal_frac = 0.35
        elif is_boss:
            heal_frac = 0.60 if member.max_hp < 100 else 0.72
        elif self.flee_trash and member.max_hp >= 480:
            heal_frac = 0.38 if s.leader_y >= 5800 else 0.48
        elif member.level >= 49 and member.max_hp >= 500:
            heal_frac = 0.55
        elif (burst_threat and member.level >= 22 and ITEM_MAGIC_PUDDING in member.items) or (71 in eids and member.max_hp < 320 and member.level >= 22):
            heal_frac = 0.90
        elif member.max_hp < 280 and (burst_threat or is_magicant_enemy or (flying_man_alive and len(enemies) >= 2) or (member.level >= 20 and len(enemies) >= 3)):
            heal_frac = 0.85
        elif 10 <= member.level < 20:
            heavy_early = any(e.enemy_id in (1, 51, 81, 82, 150) or e.hp_max >= 120 for e in enemies)
            if len(enemies) >= 3:
                heal_frac = 0.72
            elif len(enemies) == 2:
                heal_frac = 0.68 if any(e.hp_max >= 130 for e in enemies) else (0.62 if heavy_early else 0.56)
            else:
                heal_frac = 0.58 if heavy_early else 0.46
            if member.afflictions[0] == 7:  # Cold (-4 HP/turn)
                heal_frac = min(0.74, heal_frac + 0.04)
        elif member.level >= 20:
            heal_frac = 0.82 if (len(enemies) >= 4 and not has_magicant_bat) else 0.72
        elif member.max_hp >= 150:
            heal_frac = 0.60
        elif member.max_hp >= 80:
            heal_frac = 0.70
        else:
            heal_frac = 0.85 if len(enemies) >= 3 else (0.76 if len(enemies) == 2 else 0.60)

        solo_jeff = char_id == 3 and len(allies) == 1
        food_frac = 0.72 if solo_jeff else (0.65 if is_boss else 0.55)
        hp_floor = 28 if solo_jeff else 34
        need_heal, need_food = False, False
        check_targets = allies if allies else []
        for a in check_targets:
            is_ally_other = a.slot < len(s.party_ids) and s.party_ids[a.slot] != 1
            if not is_boss and len(allies) >= 2 and is_ally_other and (a.hp_max < 60 or self.flee_trash or (char_id == 1 and member.pp < 24)):
                continue
            h_thr = min(int(a.hp_max * 0.85), max(hp_floor, int(a.hp_max * heal_frac)))
            f_thr = min(int(a.hp_max * 0.80), max(hp_floor, int(a.hp_max * food_frac)))
            if a.hp_target == 0 or a.hp_target < h_thr:
                need_heal = True
            if a.hp_target == 0 or a.hp_target < f_thr:
                need_food = True
        if not check_targets:
            h_thr = min(int(member.max_hp * 0.85), max(hp_floor, int(member.max_hp * heal_frac)))
            f_thr = min(int(member.max_hp * 0.80), max(hp_floor, int(member.max_hp * food_frac)))
            need_heal = member.hp_target == 0 or member.hp_target < h_thr
            need_food = member.hp_target == 0 or member.hp_target < f_thr

        # STATUS_GROUP::CONCENTRATION (afflictions[4] != 0) disables PSI completely in battle!
        actor_b = next(
            (b for b in s.battlers if not b.is_enemy and b.slot < len(s.party_ids) and s.party_ids[b.slot] == char_id),
            None,
        )
        can_psi = member.afflictions[4] == 0 and (actor_b is None or actor_b.afflictions[4] == 0)

        # Cure Poison/Nausea/Crying/Strange via Healing beta (skip Poison when French Kiss 97 or Bomb 115 active)
        need_poison_cure = member.afflictions[0] in (4, 5) and (97 not in eids) and (is_boss or 115 not in eids)
        is_crying = member.afflictions[2] == 2 or (actor_b is not None and actor_b.afflictions[2] == 2)
        is_strange = member.afflictions[3] == 1 or (actor_b is not None and actor_b.afflictions[3] == 1)
        if (
            can_psi
            and char_id == 1
            and member.level >= 24
            and member.pp >= (8 if (is_boss or is_strange) else 14)
            and (need_poison_cure or is_crying or is_strange)
            and member.hp_target >= max(45, int(member.max_hp * (0.40 if (is_boss or is_strange) else 0.72)))
            and (is_boss or is_strange or member.hp >= int(member.max_hp * 0.65))
        ):
            return self._psi(2, PSI_HEALING_BETA)

        # Magic Pudding (+40 PP) when PP is low (keep last Pudding for Nightmare/Giygas unless emergency)
        need_pp_now = member.pp_target < (
            42 if (224 in eids and member.level >= 49 and member.items.count(ITEM_MAGIC_PUDDING) >= 2)
            else (22 if (not is_boss and (115 in eids or 44 in eids or 195 in eids) and member.items.count(ITEM_MAGIC_PUDDING) >= 2) else 16)
        )
        if (
            char_id == 1
            and need_pp_now
            and (is_boss or not self.flee_trash or member.pp_target < 16 or 224 in eids)
            and ITEM_MAGIC_PUDDING in member.items
            and member.hp_target >= max(45, int(member.max_hp * 0.40))
            and (is_boss or sum(e.hp for e in enemies) > 80)
            and (
                is_boss
                or member.items.count(ITEM_MAGIC_PUDDING) >= 3
                or (
                    not self.flee_trash
                    and member.level < 49
                    and member.pp_target < 10
                    and (member.hp_target < int(member.max_hp * 0.72) or sum(e.hp for e in enemies) >= 350)
                )
            )
        ):
            return ("item", ITEM_MAGIC_PUDDING)

        # Poo (Lv15+) knows PSI Healing gamma (20 PP): cure Diamondized/Paralyzed/KO'd Ness immediately!
        ness_b_any = next(
            (b for b in s.battlers if not b.is_enemy and b.slot < len(s.party_ids) and s.party_ids[b.slot] == 1),
            None,
        )
        ness_incap = bool(
            (s.party and s.party[0].afflictions[0] in (1, 2, 3))
            or (ness_b_any is not None and ness_b_any.afflictions[0] in (1, 2, 3))
        )
        if char_id == 4 and can_psi and ness_incap and member.pp_target >= 20:
            return self._psi(2, PSI_HEALING_GAMMA)

        # Priority kills before healing (Evil Eye Diamondize, 1-shot Loaded Dice / Bomb / solo enemy)
        evil_eye_alive = 224 in eids
        if (
            can_psi and char_id == 1 and not is_boss and member.level >= 49
            and member.pp >= 40 and member.hp_target >= 180 and evil_eye_alive
        ):
            return self._psi(1, PSI_ROCKIN_GAMMA)

        dice_eid = 44 if 44 in eids else (195 if 195 in eids else 0)
        has_pudding = ITEM_MAGIC_PUDDING in member.items
        finishable_bomb = bool(
            not is_boss and not has_magicant_bat and char_id == 1 and len(enemies) == 1
            and enemies[0].enemy_id == 115 and member.hp_target >= 110
            and ((member.level >= 22 and member.pp >= 14 and enemies[0].hp <= 150) or (member.level >= 8 and member.pp >= 10 and enemies[0].hp <= 70))
        )
        finishable_solo = bool(
            (not is_boss or only_kraken) and has_magicant_bat and len(enemies) == 1
            and 115 not in eids and 71 not in eids
            and ((enemies[0].hp <= 120 and member.hp_target >= 110) or (only_kraken and enemies[0].hp <= 110 and member.hp >= 95))
        )
        dice_low = bool(
            not is_boss and dice_eid and 115 not in eids and len(enemies) <= 2 and (
                (has_magicant_bat and member.hp >= 150 and member.hp_target >= 150 and any(e.enemy_id == dice_eid and e.hp <= 120 for e in enemies))
                or (not self.flee_trash and member.hp >= (150 if has_pudding else 85) and member.hp_target >= (180 if has_pudding else 110) and any(e.enemy_id == dice_eid and e.hp <= 220 for e in enemies))
            )
        )
        dice_kill_rockin = bool(
            not is_boss and dice_eid and has_pudding and not has_magicant_bat and char_id == 1
            and member.level >= 22 and member.pp >= 14 and member.hp >= 150 and member.hp_target >= 150
            and ((71 not in eids) or all(e.hp > 320 for e in enemies if e.enemy_id == 71))
            and any(e.enemy_id == dice_eid and e.hp <= 110 for e in enemies)
        )

        early_killable = bool(
            char_id == 1
            and 8 <= member.level < 20
            and member.hp_target >= max(35, int(member.max_hp * 0.45))
            and any(e.enemy_id not in (81, 82) and e.hp <= 30 for e in enemies)
            and (len(enemies) <= 2 or any(e.enemy_id not in (81, 82) and e.hp <= 20 for e in enemies))
        )
        # Bosses shield up and out-damage food: throw a carried Bomb once the adds are gone (PSI clears those).
        bomb = next((i for i in _ITEM_BOMBS if i in member.items), 0)
        if bomb and is_boss and member.hp_target >= int(member.max_hp * 0.40):
            big = max(enemies, key=lambda e: e.hp, default=None)
            if big is not None and big.hp >= 80 and (len(enemies) == 1 or member.pp_target < 10):
                self.target_enemy_id = big.enemy_id
                return ("item", bomb)

        if need_heal and not dice_low and not dice_kill_rockin and not finishable_solo and not finishable_bomb and not early_killable:
            # Twoson/PRV/HHV (Lv10-19): preserve Ness's PP for Rockin' & emergency Lifeup by eating
            # Hamburgers/Croissants (+50-60 HP) for non-critical heals (Lv<10 keeps Hamburgers for Titanic Ant!).
            early_food = next((fid for fid in (ITEM_CROISSANT, ITEM_HAMBURGER) if fid in member.items), 0)
            sprout_magnet_risk = (9 in eids) and member.pp_target < 10
            prefer_food_early = bool(
                char_id == 1
                and early_food
                and len(allies) <= 1
                and (
                    (
                        10 <= member.level < 20
                        and (
                            sprout_magnet_risk
                            or (not is_boss and member.hp_target >= int(member.max_hp * 0.40) and (len(enemies) <= 2 or member.hp_target >= int(member.max_hp * 0.52)))
                            or (member.max_hp - member.hp_target <= 52 and member.hp_target >= int(member.max_hp * 0.38))
                        )
                    )
                    or (
                        8 <= member.level < 10
                        and early_food == ITEM_HAMBURGER
                        and (
                            (not is_boss and member.items.count(ITEM_HAMBURGER) >= 3)
                            or (is_boss and member.pp_target < 22 and member.hp_target >= 34)
                        )
                    )
                )
            )
            if prefer_food_early:
                return ("item", early_food)
            if can_psi and char_id == 1:
                # In Cave of the Past flee_trash (s.leader_y >= 5800), prefer 8-PP Lifeup beta over 13-PP gamma above 190 HP
                if self.flee_trash and member.max_hp >= 480 and not is_boss and s.leader_y >= 5800:
                    prefer_gamma = member.hp_target < 190
                else:
                    prefer_gamma = is_boss or any(a.hp_target == 0 or a.hp_target < int(a.hp_max * 0.50) for a in allies)
                lu = _best_lifeup(member, allow_omega=len(allies) >= 2, prefer_gamma=prefer_gamma)
                if lu:
                    return self._psi(2, lu)
            if need_food or (not can_psi and need_heal) or (member.pp_target < 5 and need_heal):
                fid = _best_food(member)
                # Don't waste turns eating tiny 6-10 HP Cookie/Fruit Juice when HP is still healthy!
                if fid and not (fid in (0x58, 0x6A) and member.hp_target >= 40):
                    return ("item", fid)

        # Solo Jeff in Winters caves: Bottle Rocket tough enemies (save during flee_trash runs!)
        if char_id == 3 and len(allies) == 1 and not self.flee_trash:
            rkt = _best_rocket(member, multi=False)
            if rkt:
                big_e = next((e for e in enemies if e.hp >= 50), None)
                if big_e is not None:
                    self.target_enemy_id = big_e.enemy_id
                    return ("item", rkt)

        # Flee policy: cap Magicant & Cave of the Past failed-flee loops so we AoE-wipe fast packs instead of stalling
        has_oak = ((81 in eids) or (82 in eids)) and member.max_hp < 260
        ally_spd = max(
            (
                u16(ram, ADDR_BATTLERS_TABLE + a.slot * BATTLER_SIZE + 42)
                for a in allies
                if ram[ADDR_BATTLERS_TABLE + a.slot * BATTLER_SIZE + 15] == 0
            ),
            default=10,
        )
        enemy_spd = max(
            (
                u16(ram, ADDR_BATTLERS_TABLE + e.slot * BATTLER_SIZE + 42)
                for e in enemies
                if e.afflictions[0] not in (1, 2, 3) and e.afflictions[2] not in (1, 3, 4)
            ),
            default=0,
        )
        # EarthBound flee formula: chance = (turn*10 + ally_spd - enemy_spd)%. If enemy_spd >= ally_spd + 25
        # (e.g. Li'l UFO spd=53, Spiteful Crow spd=77 vs Lv11 Ness spd=11), flee is 0% for 3-7 turns!
        # Also, at Lv8-15 Ness's low speed makes fleeing slow <=130HP enemies (Mobile Sprout, Spinning Robo,
        # Cultist, Mushroom) average ~4 turns of free damage / PSI Magnet / Call for Help; fighting them
        # immediately is faster, safer, and preserves PP (still always flee Territorial Oak & Mushroomized!).
        is_mushroomized = member.afflictions[1] != 0 or (actor_b is not None and actor_b.afflictions[1] != 0)
        unfleeable_fast = bool(
            (
                10 <= member.level < 20
                and not has_oak
                and not is_magicant_enemy
                and not any(e in ENEMY_UW_GRIND_IDS for e in eids)
                and sum(e.hp for e in enemies) <= 220
                and enemy_spd >= ally_spd + 25
            )
            or (solo_jeff and sum(e.hp for e in enemies) <= 60 and enemy_spd >= ally_spd + 20)
        )
        has_sand_lot_bat = char_id == 1 and equipped_item_id(s, 0, 0) == ITEM_SAND_LOT_BAT
        cultist_fight = bool(
            char_id == 1
            and 1 in eids
            and not has_oak
            and not is_mushroomized
            and (has_sand_lot_bat or member.pp_target >= 10 or len(enemies) == 1)
        )
        easy_early_fight = bool(
            not has_oak
            and not is_mushroomized
            and (
                (
                    char_id == 1
                    and (
                        (10 <= member.level <= 15 and (
                            cultist_fight
                            or (len(enemies) == 1 and enemies[0].hp_max <= 85 and not any(e in ENEMY_UW_GRIND_IDS for e in eids))
                        ))
                        or (8 <= member.level < 10 and len(enemies) == 1 and enemies[0].hp_max <= 40)
                    )
                )
                or (solo_jeff and (
                    (sum(e.hp for e in enemies) <= 70 and all(e.enemy_id != 210 for e in enemies))
                    or (sum(e.hp for e in enemies) <= 95 and member.hp_target >= 28)
                ))
            )
        )
        # If Oak + 2+ Sprouts (grp 44) and Oak is full HP (>125), 1x Rockin' alpha (max 120 dmg)
        # safely wipes/cripples the Sprouts without triggering Oak's explosion, then we flee Oak!
        oak_pack_nuke = bool(
            can_psi
            and char_id == 1
            and not is_boss
            and has_oak
            and len(enemies) >= 3
            and member.level >= 8
            and member.pp_target >= 20
            and all(e.hp > 125 for e in enemies if e.enemy_id in (81, 82))
        )
        if oak_pack_nuke:
            return self._psi(1, PSI_ROCKIN_ALPHA)
        dice_alive = bool(dice_eid)
        only_slow_spheres = bool(enemies) and not is_boss and all(e.enemy_id == 71 for e in enemies)
        low_level_pack_flee = (
            len(enemies) >= 2 and member.level <= 3 and not (char_id == 3 and len(allies) == 1 and not self.flee_trash)
        )
        magicant_nuke_pack = False
        early_magicant_pack = char_id == 1 and not dice_alive and (
            (member.max_hp < 180 and (115 in eids or 133 in eids or (len(enemies) >= 2 and (138 in eids or 97 in eids or 17 in eids))))
            or (member.max_hp < 260 and len(enemies) >= 2 and (17 in eids or (115 in eids and not flying_man_alive)))
            or (member.max_hp < 280 and len(enemies) >= 3 and (133 in eids or 138 in eids or 97 in eids or 17 in eids or 71 in eids or (115 in eids and not flying_man_alive)))
        )
        dice_swarmed = dice_alive and (
            (not flying_man_alive and len(enemies) >= 4)
            or (not flying_man_alive and member.max_hp < 260 and 115 in eids and len(enemies) >= 2)
            or (
                member.level >= 22
                and (len(enemies) >= 4 or (len(enemies) >= 3 and not flying_man_alive and member.max_hp < 260))
            )
        )
        # Solo Jeff with low HP and no food: flee dangerous fights instead of suiciding
        jeff_low_no_food = (
            char_id == 3
            and len(allies) == 1
            and _best_food(member) == 0
            and member.hp_target < int(member.max_hp * 0.55)
        )
        if only_slow_spheres or has_oak or (is_mushroomized and (self.flee_trash or (member.level < 20 and len(enemies) >= 2))):
            max_runs = 20 if (only_slow_spheres or has_oak or self.flee_trash) else 6
        elif not is_boss and 115 in eids and not flying_man_alive and member.max_hp < 260:
            max_runs = 10
        elif jeff_low_no_food:
            max_runs = 10
        elif early_magicant_pack or dice_swarmed or (not can_psi and is_magicant_enemy):
            explosive_swarm = (dice_swarmed and not flying_man_alive and member.max_hp < 320 and (71 in eids or 115 in eids)) or (not can_psi and is_magicant_enemy)
            max_runs = 20 if explosive_swarm else (6 if not flying_man_alive else 2)
        elif self.flee_trash and member.max_hp >= 480:
            max_runs = 15 if s.leader_y >= 5800 else (2 if (evil_eye_alive and member.pp >= 75) else 6)
        elif self.flee_trash and flying_man_alive and member.max_hp < 280 and 17 in eids:
            max_runs = 1
        elif self.flee_trash and (10 <= member.level <= 15 or member.level < 8):
            max_runs = 8
        elif self.flee_trash and 8 <= member.level < 10 and len(enemies) <= 2:
            max_runs = 3
        elif self.flee_trash:
            max_runs = 6
        elif low_level_pack_flee:
            max_runs = 4
        else:
            max_runs = 2
        # Early game, a failed Run is a free enemy turn and odds start near 10%/turn: after two, fight.
        # (Lv10+ flee_trash walks keep their own cap: there Ness outlasts a long escape but not repeated packs.)
        if 8 <= member.level < 20 and (is_mushroomized or not self.flee_trash or member.level < 10) and char_id == 1 and not has_oak and not only_slow_spheres and not is_magicant_enemy:
            max_runs = min(max_runs, 2)
        fast_magicant_nuke = bool(
            has_magicant_bat
            and is_magicant_enemy
            and can_psi
            and not dice_alive
            and 71 not in eids
            and 115 not in eids
            and len(enemies) >= 3
            and member.pp_target >= 28
            and enemy_spd >= ally_spd + 15
        )
        if (
            not is_boss
            and not unfleeable_fast
            and not easy_early_fight
            and not fast_magicant_nuke
            and (not evil_eye_alive or self.flee_trash)
            and (not dice_alive or dice_swarmed or (self.flee_trash and not has_magicant_bat) or not can_psi)
            and self._run_tries < max_runs
            and (
                has_oak
                or only_slow_spheres
                or (is_mushroomized and (self.flee_trash or (member.level < 20 and len(enemies) >= 2)))
                or self.flee_trash
                or len(enemies) >= 4
                or low_level_pack_flee
                or jeff_low_no_food
                or early_magicant_pack
                or dice_swarmed
                or (not can_psi and is_magicant_enemy)
            )
        ):
            return ("run", 0) if char_id == leader_cid else ("defend", 0)

        # Brace (Defend halves explosion damage!) at Lv22+ whenever Sphere (71) or Bomb (115) + Flying Man could detonate
        if char_id == 1 and not is_boss and not dice_alive and member.level >= 22 and flying_man_alive and (
            (member.max_hp < 320 and 71 in eids) or (member.max_hp < 260 and 115 in eids)
        ):
            return ("defend", 0)

        # Magicant Lv14-27 tanking: Shield alpha + Defend while Flying Man clears multi-enemy packs
        # (At Lv22+, never stall on Loaded Dice — nuke it with PSI Rockin' beta before it calls Care Free Bombs!)
        if (
            char_id == 1 and not is_boss and not self.flee_trash and flying_man_alive
            and (member.level < 22 or not dice_alive)
            and member.max_hp < 280 and len(enemies) >= 2 and any(e.hp >= 180 for e in enemies)
        ):
            if can_psi and not self._shield_up and member.pp >= 16:
                return self._psi(3, PSI_SHIELD_ALPHA)
            return ("defend", 0)

        # Shield alpha once per tough non-flee fight (skip Lv<22 3+ packs where slow Shield leaves Turn 1 undefended)
        finishable_pack = member.level >= 22 and len(enemies) >= 2 and any(e.hp <= 180 for e in enemies) and 71 not in eids
        if (
            can_psi
            and char_id == 1 and (not is_boss or only_kraken) and not self.flee_trash and not self._shield_up
            and not uw_grind_target and not evil_eye_alive and not finishable_pack
            and (not dice_alive or (member.max_hp < 320 and len(enemies) >= 2)) and 115 not in eids and member.level >= 22 and member.pp >= 24 and member.hp >= 85
            and any(e.hp >= 180 for e in enemies)
        ):
            return self._psi(3, PSI_SHIELD_ALPHA)

        # Single-target priority: Loaded Dice > Evil Eye > French Kiss > Care Free Bomb > 1-shot kill > Mushroom / UFO / Cultist
        if dice_eid:
            self.target_enemy_id = dice_eid
        elif evil_eye_alive and not is_boss:
            self.target_enemy_id = 224
        elif 97 in eids and not is_boss:
            self.target_enemy_id = 97
        elif 115 in eids and not is_boss:
            self.target_enemy_id = 115
        elif member.level < 20 and len(enemies) >= 2:
            killable = [e for e in enemies if e.enemy_id not in (81, 82) and e.hp <= 42]
            if killable:
                self.target_enemy_id = min(killable, key=lambda e: e.hp).enemy_id
            elif 7 in eids and not is_boss:
                self.target_enemy_id = 7
            elif 150 in eids and not is_boss:
                self.target_enemy_id = 150
            elif 1 in eids:
                self.target_enemy_id = 1

        if not can_psi:
            return ("bash", 0)

        # Endgame Lv 49+ PSI Rockin' gamma: solo UW dinos, Evil Eye, or late-game packs
        if (
            char_id == 1
            and not is_boss
            and member.level >= 49
            and member.pp >= 55
            and (
                evil_eye_alive
                or uw_grind_target
                or (not self.flee_trash and len(enemies) >= 2 and any(e.enemy_id in _LATE_PACK_ENEMY_IDS for e in enemies))
            )
        ):
            return self._psi(1, PSI_ROCKIN_GAMMA)

        # Mid-game PSI Rockin' beta / alpha (never AoE-detonate Uncontrollable Sphere 71 while max_hp < 320!)
        safe_rockin_71 = (71 not in eids) or (member.max_hp >= 320 and all(e.hp > 320 for e in enemies if e.enemy_id == 71))
        if finishable_bomb or dice_kill_rockin:
            if member.level >= 22 and member.pp >= 14:
                return self._psi(1, PSI_ROCKIN_BETA)
            return self._psi(1, PSI_ROCKIN_ALPHA)
        safe_bomb_aoe = (115 not in eids) or flying_man_alive or member.max_hp >= 260 or len(enemies) == 1
        if (
            char_id == 1 and not is_boss and member.level >= 22 and safe_rockin_71 and safe_bomb_aoe
            and member.pp >= (22 if (has_pudding or has_magicant_bat or dice_alive or len(enemies) >= 3) else 38)
            and (
                magicant_nuke_pack
                or (not dice_alive and (len(enemies) >= 3 or (115 in eids and len(enemies) >= 2)))
                or (115 in eids and has_pudding and not has_magicant_bat)
                or (
                    dice_alive
                    and (has_pudding or not self.flee_trash)
                    and not (has_magicant_bat and any(e.enemy_id == dice_eid and e.hp <= 120 for e in enemies))
                    and ((len(enemies) >= 3 if has_magicant_bat else len(enemies) >= 2) or (not has_magicant_bat and any(e.enemy_id == dice_eid and e.hp > 90 for e in enemies)))
                )
            )
        ):
            return self._psi(1, PSI_ROCKIN_BETA)
        eff_pp = member.pp_target
        if char_id == 1 and member.level >= 8 and not is_mushroomized:
            if is_boss and (len(enemies) >= 2 or ENEMY_TITANIC_ANT in eids) and eff_pp >= 10:
                return self._psi(1, PSI_ROCKIN_ALPHA)
            safe_oak_aoe = (not has_oak) or all(e.hp > 125 for e in enemies if e.enemy_id in (81, 82))
            if not is_boss and not has_magicant_bat and not dice_alive and 71 not in eids and safe_oak_aoe:
                if member.level < 10:
                    if len(enemies) >= 3 and eff_pp >= 22:
                        return self._psi(1, PSI_ROCKIN_ALPHA)
                elif member.level < 20:
                    if len(enemies) >= 3 and eff_pp >= 10 and (not self.flee_trash or sum(e.hp for e in enemies) > 100):
                        return self._psi(1, PSI_ROCKIN_ALPHA)
                    heavy_duo = len(enemies) == 2 and (
                        (150 in eids and 51 in eids)
                        or (150 in eids and sum(e.hp for e in enemies) >= 130)
                        or (1 in eids and not has_sand_lot_bat)
                    )
                    if heavy_duo and eff_pp >= 10:
                        return self._psi(1, PSI_ROCKIN_ALPHA)
                    if len(enemies) == 2 and sum(e.hp for e in enemies) >= 120 and eff_pp >= 25:
                        return self._psi(1, PSI_ROCKIN_ALPHA)
                elif len(enemies) >= 2 and eff_pp >= 18:
                    if member.level >= 22 and eff_pp >= 28 and safe_rockin_71:
                        return self._psi(1, PSI_ROCKIN_BETA)
                    return self._psi(1, PSI_ROCKIN_ALPHA)
        if char_id == 2 and member.level >= 8 and (is_boss or any(e.hp >= 180 for e in enemies)):
            if member.level >= 16 and member.pp >= 14:
                return self._psi(1, PSI_FREEZE_BETA)
            if member.pp >= 9:
                return self._psi(1, PSI_FREEZE_ALPHA)

        # Paralyzed actors cannot Bash ("body is numb!"): finish enemies with PSI instead
        if char_id == 1 and (member.afflictions[0] == 3 or (actor_b is not None and actor_b.afflictions[0] == 3)):
            if member.level >= 22 and member.pp >= 14 and any(e.hp > 85 for e in enemies):
                return self._psi(1, PSI_ROCKIN_BETA)
            if member.level >= 8 and member.pp >= 10:
                return self._psi(1, PSI_ROCKIN_ALPHA)

        return ("bash", 0)

    def action(self, ram: bytes, s: Snapshot, frame: int) -> tuple[str, ...]:
        """Return controller buttons for one battle frame."""
        if frame - self._last_frame > 600:  # previous battle ended without on_battle_end (wipe, scripted exit)
            self.on_battle_end()
        self._last_frame = frame
        if self._hold_rem > 0:
            self._hold_rem -= 1
            return self._hold
        if self._cool > 0:
            self._cool -= 1
            return ()

        fw = s.focus_window
        if fw != self._last_fw:
            self._last_fw = fw
            self._sub_frames = 0
            if fw == WIN_TEXT_BATTLE:
                if self._last_menu_intent == "run":
                    self._run_tries += 1
                    self._last_menu_intent = ""
                self._turn_dispatched = True
            elif fw in (WIN_BATTLE_MENU, WIN_BATTLE_MENU_JEFF, WIN_BATTLE_MENU_EXT):
                if self._turn_dispatched:
                    self._battle_turns += 1
                    self._turn_dispatched = False
                    self._last_menu_intent = ""
                self._stall_menus += 1
        else:
            self._sub_frames += 1
        stalled = self._stalled(s, frame)
        if stalled:
            self.intent, self.item, self.target_enemy_id = "bash", 0, 0

        if fw == WIN_TEXT_BATTLE or (fw == WIN_NONE and (s.text_waiting or s.blinking_triangle)):
            return self._pulse(("A",), cool=2)

        if fw in WIN_ALLY_SELECT_WINDOWS:
            ms = read_menu_state(ram, fw)
            if not (ms and ms.options):
                return () if self._sub_frames < 20 else self._pulse(("A",), cool=4)
            if True:
                if self.item == ITEM_MAGIC_PUDDING:
                    opt = next((o for o in ms.options if o.userdata == 1), ms.options[0])
                    return self._pulse(steer_menu_button(ms, opt), cool=4)
                if self.item in (ITEM_HORN_OF_LIFE, ITEM_SECRET_HERB) or (self.intent == "psi" and self.psi_id == PSI_HEALING_GAMMA):
                    ness_para = (
                        self.intent == "psi" and self.psi_id == PSI_HEALING_GAMMA
                        and any(not b.is_enemy and b.slot < len(s.party_ids) and s.party_ids[b.slot] == 1 and b.afflictions[0] in (1, 2, 3) for b in s.battlers)
                    )
                    if ness_para:
                        opt = next((o for o in ms.options if o.userdata == 1), ms.options[0])
                        return self._pulse(steer_menu_button(ms, opt), cool=4)
                    dead = [b for b in s.battlers if not b.is_enemy and b.slot < s.party_count and (b.consciousness == 0 or b.hp_target == 0)]
                    if dead:
                        paula_d = next((b for b in dead if b.slot < len(s.party_ids) and s.party_ids[b.slot] == 2), dead[0])
                        want_cid = s.party_ids[paula_d.slot] if paula_d.slot < len(s.party_ids) else 2
                        opt = next((o for o in ms.options if o.userdata == want_cid), ms.options[0])
                        return self._pulse(steer_menu_button(ms, opt), cool=4)
                if self.want_poison or (self.intent == "psi" and self.psi_id in (PSI_SHIELD_ALPHA, PSI_SHIELD_BETA, PSI_HEALING_BETA)):
                    opt = next((o for o in ms.options if o.userdata == 1), ms.options[0])
                    btn = steer_menu_button(ms, opt)
                    if self.intent == "psi" and self.psi_id in (PSI_SHIELD_ALPHA, PSI_SHIELD_BETA) and btn == ("A",):
                        self._shield_up = True
                    return self._pulse(btn, cool=4)
                alive_slots = [
                    b for b in s.battlers
                    if not b.is_enemy and b.slot < s.party_count and b.consciousness == 1 and b.hp > 0 and b.hp_max > 0
                    and ram[ADDR_BATTLERS_TABLE + b.slot * BATTLER_SIZE + 29] not in (1, 2)
                ]
                if s.giygas_phase == 0:
                    sturdy = [b for b in alive_slots if b.hp_max >= 60 or (b.slot < len(s.party_ids) and s.party_ids[b.slot] == 1)]
                    if sturdy:
                        alive_slots = sturdy
                if alive_slots:
                    worst = min(alive_slots, key=lambda b: (0 if b.hp_target == 0 else 1, b.hp_target / b.hp_max))
                    want_cid = s.party_ids[worst.slot] if worst.slot < len(s.party_ids) else 1
                    opt = next((o for o in ms.options if o.userdata == want_cid), ms.options[0])
                    return self._pulse(steer_menu_button(ms, opt), cool=4)
            return self._pulse(("A",), cool=4)

        if stalled and fw in (WIN_PSI_CATEGORIES, WIN_INVENTORY, WIN_TEXT_STANDARD) and read_menu_state(ram, fw) is not None:
            return self._pulse(("B",), cool=6)

        if fw == WIN_TARGET_NAME:
            want_eid = self.target_enemy_id
            if want_eid and self._sub_frames < 60:
                cur_b, cur_row = flashing_enemy_battler(ram, s)
                want_b = next((b for b in s.battlers if b.is_enemy and b.consciousness == 1 and b.hp > 0 and b.enemy_id == want_eid), None)
                if want_b is not None and (cur_b is None or cur_b.enemy_id != want_eid):
                    want_row = ram[ADDR_BATTLERS_TABLE + want_b.slot * BATTLER_SIZE + BATTLER_ROW_OFF]
                    btn = (("DOWN",) if cur_row == 1 else ("UP",)) if want_row != cur_row else ("RIGHT",)
                    return self._pulse(btn, cool=6)
            return self._pulse(("A",), cool=4)

        if fw == WIN_ITEM_PSI_TARGET:
            return self._pulse(("A",), cool=4)

        if fw in (WIN_BATTLE_MENU, WIN_BATTLE_MENU_JEFF, WIN_BATTLE_MENU_EXT):
            if self._sub_frames <= 4:
                return ()
            # Rolling-HP pause so HP finishes rolling UP after a heal before enemy attacks hit!
            if (
                s.giygas_phase == 1
                and active_battle_char_id(s) == 1
                and self._sub_frames < 2400
                and s.party
                and s.party[0].hp < s.party[0].hp_target
                and s.party[0].hp < min(s.party[0].max_hp - 30, 520)
                and s.party[0].hp_target >= 460
            ):
                return ()
            if (
                s.giygas_phase == 0
                and active_battle_char_id(s) == 1
                and self._sub_frames < 360
                and s.party
                and s.party[0].level < 20
                and s.party[0].hp < s.party[0].hp_target
                and s.party[0].hp < min(s.party[0].hp_target - 5, int(s.party[0].max_hp * 0.72))
            ):
                return ()
            ms = read_menu_state(ram, fw)
            stall_lim = 2460 if s.giygas_phase == 1 else (420 if (s.party and s.party[0].level < 20) else 60)
            if (stalled or self._sub_frames > stall_lim) and ms and ms.options:
                return self._pulse(steer_menu_button(ms, ms.options[0]), cool=4)
            self.intent, self.item = self._choose_intent(ram, s)
            if ms and ms.options:
                want_ud = _INTENT_USERDATA.get(self.intent, 1)
                opt = next((o for o in ms.options if o.userdata == want_ud), None)
                if opt is None:
                    if self._sub_frames < 20:
                        return ()
                    opt = ms.options[0]
                btn = steer_menu_button(ms, opt)
                if btn == ("A",):
                    self._last_menu_intent = self.intent
                return self._pulse(btn, cool=4)
            return self._pulse(("A",), cool=4)

        # Submenu stall failsafe: back out to main battle menu & Bash
        if self._sub_frames > 75 and (
            fw in (WIN_PSI_CATEGORIES, WIN_INVENTORY)
            or (fw == WIN_TEXT_STANDARD and (ms_tmp := read_menu_state(ram, fw)) is not None and bool(ms_tmp.options))
        ):
            self.intent = "bash"
            return self._pulse(("B",), cool=6)

        if fw == WIN_PSI_CATEGORIES:
            ms = read_menu_state(ram, fw)
            if ms and ms.options:
                opt = next((o for o in ms.options if o.userdata == self.psi_cat), None)
                return self._pulse(steer_menu_button(ms, opt), cool=4) if opt is not None else self._pulse(("B",), cool=6)
            return ()

        if fw == WIN_TEXT_STANDARD:
            ms = read_menu_state(ram, fw)
            if ms and ms.options:
                opt = next((o for o in ms.options if o.userdata == self.psi_id), None)
                if opt is None:
                    row0 = [o for o in ms.options if o.text_y == 0]
                    opt = min(row0, key=lambda o: o.text_x) if row0 else ms.options[0]
                return self._pulse(steer_menu_button(ms, opt), cool=4)
            return self._pulse(("A",), cool=2)

        if fw == WIN_INVENTORY:
            ms = read_menu_state(ram, fw)
            char_id = active_battle_char_id(s)
            member = next((m for m in s.party if m.char_id == char_id), s.party[0] if s.party else None)
            if member is not None and (not ms or len(ms.options) < len(member.items) or self._sub_frames < 6):
                if self._sub_frames < 30:
                    return ()
            if ms and ms.options and member is not None:
                opt = None
                for fid in (self.item, *FOOD_HEAL_PRIORITY):
                    if fid and fid in member.items:
                        idx = member.items.index(fid)
                        if idx < len(ms.options):
                            opt = ms.options[idx]
                            break
                return self._pulse(steer_menu_button(ms, opt), cool=4) if opt is not None else self._pulse(("B",), cool=6)
            return ()

        if fw != WIN_NONE:
            return self._pulse(("A",), cool=4)
        return ("A",) if frame % 8 < 2 else ()
