"""Offline unit tests for EarthBound WRAM observation and completion tracking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from snes.earthbound.battle import BattleController, _best_lifeup
from snes.earthbound.bot import (
    MAX_WIPES_NO_GAIN,
    MAX_WIPES_PER_RUN,
    EarthBoundRunner,
    StepOutcome,
    _Watchdog,
    play_route,
)
from snes.earthbound.nav import steer_towards
from snes.earthbound.ram import (
    ADDR_BATTLE_MODE_FLAG,
    ADDR_BATTLERS_TABLE,
    ADDR_BG3_Y_POS,
    ADDR_CURRENT_BATTLE_GROUP,
    ADDR_CURRENT_FOCUS_WINDOW,
    ADDR_EVENT_FLAGS,
    ADDR_GAME_STATE,
    ADDR_GIYGAS_PHASE,
    ADDR_INIDISP_MIRROR,
    ADDR_LOADED_COLLISION_TILES,
    ADDR_OPEN_WINDOW_TABLE,
    ADDR_PARTY_CHARACTERS,
    ADDR_PENDING_INTERACTIONS,
    ADDR_PIRACY_FLAG,
    ADDR_RESPAWN_X,
    ADDR_RESPAWN_Y,
    ADDR_WINDOW_STATS,
    BATTLER_SIZE,
    CREDITS_MIN_FRAMES,
    ENEMY_STARMAN_JR,
    ENEMY_TITANIC_ANT,
    FLG_MYHOME_SLEEPNES_APPEAR,
    FLG_ONET_DAYBREAK,
    FLG_WIN_GIEGU,
    ITEM_HAMBURGER,
    PSI_HEALING_GAMMA,
    PSI_LIFEUP_ALPHA,
    PSI_ROCKIN_ALPHA,
    WIN_BATTLE_MENU,
    WIN_GIVE_TARGET,
    WIN_NONE,
    WIN_TEXT_BATTLE,
    CompletionTracker,
    PartyMember,
    collision_byte,
    event_flag,
    extract_walkability_grid,
    observe,
)


def _blank_wram() -> bytearray:
    buf = bytearray(0x20000)
    # Default no focus window (-1 = 0xFFFF) and full brightness (0x0F)
    buf[ADDR_CURRENT_FOCUS_WINDOW : ADDR_CURRENT_FOCUS_WINDOW + 2] = (0xFFFF).to_bytes(2, "little")
    buf[ADDR_INIDISP_MIRROR] = 0x0F
    return buf


@pytest.mark.game
def test_event_flag_1_indexed_bit_layout() -> None:
    buf = _blank_wram()
    # Flag 1 -> byte 0, bit 0; Flag 9 -> byte 1, bit 0; FLG_WIN_GIEGU (0x49 = 73) -> byte 9, bit 0
    buf[ADDR_EVENT_FLAGS + 0] = 0x01
    buf[ADDR_EVENT_FLAGS + 1] = 0x01
    buf[ADDR_EVENT_FLAGS + 9] = 0x01
    ram = bytes(buf)
    assert event_flag(ram, 1) is True
    assert event_flag(ram, 2) is False
    assert event_flag(ram, 9) is True
    assert event_flag(ram, FLG_WIN_GIEGU) is True
    assert event_flag(ram, FLG_ONET_DAYBREAK) is False


@pytest.mark.game
def test_observe_overworld_and_sleeping_intro_gate() -> None:
    buf = _blank_wram()
    gs = ADDR_GAME_STATE
    buf[gs + 122] = 1  # Ness in party
    buf[gs + 130 : gs + 132] = (8120).to_bytes(2, "little")
    buf[gs + 134 : gs + 136] = (1106).to_bytes(2, "little")
    buf[gs + 174] = 1  # party_count
    buf[gs + 193] = 1  # text_speed = Fast
    # Ness char_struct (slot 0)
    p0 = ADDR_PARTY_CHARACTERS
    buf[p0 + 5] = 1  # lv
    buf[p0 + 10 : p0 + 12] = (30).to_bytes(2, "little")
    buf[p0 + 69 : p0 + 71] = (30).to_bytes(2, "little")

    snap = observe(bytes(buf))
    assert snap.mode == "overworld"
    assert snap.controllable is True
    assert (snap.leader_x, snap.leader_y) == (8120, 1106)
    assert snap.text_speed == 1
    assert snap.piracy_flag == 0
    assert len(snap.party) == 1 and snap.party[0].hp == 30

    # Setting FLG_MYHOME_SLEEPNES_APPEAR gates controllable -> False (intro sleeping cutscene)
    idx = FLG_MYHOME_SLEEPNES_APPEAR - 1
    buf[ADDR_EVENT_FLAGS + (idx >> 3)] |= 1 << (idx & 7)
    snap_sleep = observe(bytes(buf))
    assert snap_sleep.mode == "cutscene"
    assert snap_sleep.controllable is False


@pytest.mark.game
def test_toroidal_collision_grid() -> None:
    buf = _blank_wram()
    # Mark tile (1015, 138) solid (0x80)
    tx, ty = 1015, 138
    buf[ADDR_LOADED_COLLISION_TILES + (((ty & 0x3F) << 6) | (tx & 0x3F))] = 0x80
    ram = bytes(buf)
    assert collision_byte(ram, tx, ty) == 0x80
    grid, otx, oty = extract_walkability_grid(ram, tx * 8 + 4, ty * 8 + 4, radius_tiles=4)
    assert grid[ty - oty, tx - otx] == False  # noqa: E712
    assert grid[ty - oty, tx - otx - 1] == True  # noqa: E712


@pytest.mark.game
def test_completion_tracker_requires_giygas_and_sustained_credits() -> None:
    buf = _blank_wram()
    tracker = CompletionTracker()
    # Credits scroll without FLG_WIN_GIEGU (even with giygas_phase==$FFFF) must not trigger completion
    buf[ADDR_GIYGAS_PHASE : ADDR_GIYGAS_PHASE + 2] = (0xFFFF).to_bytes(2, "little")
    for f in range(1, CREDITS_MIN_FRAMES + 10):
        buf[ADDR_BG3_Y_POS : ADDR_BG3_Y_POS + 2] = f.to_bytes(2, "little")
        tracker.update(observe(bytes(buf)), f)
    assert tracker.giygas_defeated is False
    assert tracker.game_complete is False

    # Latch Giygas defeated (FLG_WIN_GIEGU), then advance BG3_Y_POS monotonically
    idx = FLG_WIN_GIEGU - 1
    buf[ADDR_EVENT_FLAGS + (idx >> 3)] |= 1 << (idx & 7)
    for f in range(1, CREDITS_MIN_FRAMES + 5):
        buf[ADDR_BG3_Y_POS : ADDR_BG3_Y_POS + 2] = f.to_bytes(2, "little")
        tracker.update(observe(bytes(buf)), 500 + f)
    assert tracker.giygas_defeated is True
    assert tracker.game_complete is True


@pytest.mark.game
def test_observe_battle_table_and_signed_window_option_count() -> None:
    buf = _blank_wram()
    # Active Starman Jr. encounter in BATTLERS_TABLE slot 8
    buf[ADDR_BATTLE_MODE_FLAG : ADDR_BATTLE_MODE_FLAG + 2] = (1).to_bytes(2, "little")
    buf[ADDR_CURRENT_BATTLE_GROUP : ADDR_CURRENT_BATTLE_GROUP + 2] = (474).to_bytes(2, "little")
    s8 = ADDR_BATTLERS_TABLE + 8 * BATTLER_SIZE
    buf[s8 : s8 + 2] = ENEMY_STARMAN_JR.to_bytes(2, "little")
    buf[s8 + 12] = 1  # conscious
    buf[s8 + 14] = 1  # enemy
    buf[s8 + 17 : s8 + 19] = (200).to_bytes(2, "little")
    buf[s8 + 19 : s8 + 21] = (200).to_bytes(2, "little")
    buf[s8 + 21 : s8 + 23] = (200).to_bytes(2, "little")
    # Focus window 1 with no menu (-1 = 0xFFFF in option_count)
    buf[ADDR_CURRENT_FOCUS_WINDOW : ADDR_CURRENT_FOCUS_WINDOW + 2] = (1).to_bytes(2, "little")
    buf[ADDR_OPEN_WINDOW_TABLE + 2 : ADDR_OPEN_WINDOW_TABLE + 4] = (0).to_bytes(2, "little")
    buf[ADDR_WINDOW_STATS + 43 : ADDR_WINDOW_STATS + 45] = (0xFFFF).to_bytes(2, "little")
    buf[ADDR_WINDOW_STATS + 45 : ADDR_WINDOW_STATS + 47] = (0xFFFF).to_bytes(2, "little")

    snap = observe(bytes(buf))
    assert snap.mode == "battle"
    assert snap.battle_group == 474
    assert snap.window_option == -1
    assert snap.window_option_count == -1
    assert len(snap.battlers) == 1
    assert snap.battlers[0].enemy_id == ENEMY_STARMAN_JR
    assert snap.battlers[0].is_enemy is True
    assert snap.battlers[0].hp == 200


def _make_battle_wram(
    *,
    level: int = 12,
    hp: int = 120,
    max_hp: int = 120,
    pp: int = 35,
    max_pp: int = 35,
    ally_spd: int = 12,
    items: tuple[int, ...] = (),
    battle_group: int = 44,
    enemies: list[tuple[int, int, int, int]],  # (enemy_id, hp, hp_max, speed)
    focus_window: int = WIN_BATTLE_MENU,
) -> bytes:
    buf = _blank_wram()
    gs = ADDR_GAME_STATE
    buf[gs + 122] = 1
    buf[gs + 174] = 1
    p0 = ADDR_PARTY_CHARACTERS
    buf[p0 + 5] = level
    buf[p0 + 10 : p0 + 12] = max_hp.to_bytes(2, "little")
    buf[p0 + 12 : p0 + 14] = max_pp.to_bytes(2, "little")
    buf[p0 + 69 : p0 + 71] = hp.to_bytes(2, "little")
    buf[p0 + 71 : p0 + 73] = hp.to_bytes(2, "little")
    buf[p0 + 75 : p0 + 77] = pp.to_bytes(2, "little")
    buf[p0 + 77 : p0 + 79] = pp.to_bytes(2, "little")
    for idx, iid in enumerate(items[:14]):
        buf[p0 + 38 + idx] = iid
    buf[ADDR_BATTLE_MODE_FLAG : ADDR_BATTLE_MODE_FLAG + 2] = (1).to_bytes(2, "little")
    buf[ADDR_CURRENT_BATTLE_GROUP : ADDR_CURRENT_BATTLE_GROUP + 2] = battle_group.to_bytes(2, "little")
    buf[ADDR_CURRENT_FOCUS_WINDOW : ADDR_CURRENT_FOCUS_WINDOW + 2] = focus_window.to_bytes(2, "little")
    # Ally slot 0
    s0 = ADDR_BATTLERS_TABLE
    buf[s0 + 0 : s0 + 2] = (1).to_bytes(2, "little")
    buf[s0 + 12] = 1
    buf[s0 + 14] = 0
    buf[s0 + 17 : s0 + 19] = hp.to_bytes(2, "little")
    buf[s0 + 19 : s0 + 21] = hp.to_bytes(2, "little")
    buf[s0 + 21 : s0 + 23] = max_hp.to_bytes(2, "little")
    buf[s0 + 42 : s0 + 44] = ally_spd.to_bytes(2, "little")
    # Enemies starting at slot 8
    for i, (eid, ehp, emax, espd) in enumerate(enemies):
        sb = ADDR_BATTLERS_TABLE + (8 + i) * BATTLER_SIZE
        buf[sb : sb + 2] = eid.to_bytes(2, "little")
        buf[sb + 12] = 1
        buf[sb + 14] = 1
        buf[sb + 17 : sb + 19] = ehp.to_bytes(2, "little")
        buf[sb + 19 : sb + 21] = ehp.to_bytes(2, "little")
        buf[sb + 21 : sb + 23] = emax.to_bytes(2, "little")
        buf[sb + 42 : sb + 44] = espd.to_bytes(2, "little")
    return bytes(buf)


@pytest.mark.game
def test_battle_flee_turn_counting_and_speed_aware_tactics() -> None:
    # 1. Fast Li'l UFO (spd=53) + Spinning Robo (spd=12) vs Lv12 Ness (spd=12):
    #    unfleeable_fast triggers and casts PSI Rockin' alpha instead of wasting 5+ turns running.
    ram_ufo = _make_battle_wram(level=12, hp=120, max_hp=120, pp=35, max_pp=35, ally_spd=12, enemies=[(150, 93, 93, 53), (51, 90, 90, 12)])
    bc = BattleController()
    bc.flee_trash = True
    assert bc._choose_intent(ram_ufo, observe(ram_ufo)) == ("psi", PSI_ROCKIN_ALPHA)

    # 2. Pokey's scripted cultist ambush (group 436: 2x Insane Cultist + Spiteful Crow):
    #    casts PSI Rockin' alpha immediately at >=10 PP.
    ram_ambush = _make_battle_wram(
        level=12, hp=120, max_hp=120, pp=20, max_pp=35, ally_spd=12, battle_group=436,
        enemies=[(1, 94, 94, 15), (1, 94, 94, 15), (126, 24, 24, 77)],
    )
    bc2 = BattleController()
    bc2.flee_trash = False
    assert bc2._choose_intent(ram_ambush, observe(ram_ambush)) == ("psi", PSI_ROCKIN_ALPHA)

    # 3. _run_tries counts actual dispatched run turns (WIN_BATTLE_MENU -> WIN_TEXT_BATTLE), not menu pulses.
    ram_menu = _make_battle_wram(level=12, hp=120, max_hp=120, pp=35, max_pp=35, ally_spd=12, enemies=[(81, 145, 145, 5)], focus_window=WIN_BATTLE_MENU)
    ram_text = _make_battle_wram(level=12, hp=120, max_hp=120, pp=35, max_pp=35, ally_spd=12, enemies=[(81, 145, 145, 5)], focus_window=WIN_TEXT_BATTLE)
    bc3 = BattleController()
    bc3.flee_trash = True
    assert bc3._choose_intent(ram_menu, observe(ram_menu)) == ("run", 0)
    for f in range(1, 20):
        bc3.action(ram_menu, observe(ram_menu), f)
    bc3._last_menu_intent = "run"
    assert bc3._run_tries == 0
    for f in range(20, 28):
        bc3.action(ram_text, observe(ram_text), f)
    assert bc3._run_tries == 1
    for f in range(28, 36):
        bc3.action(ram_menu, observe(ram_menu), f)
    assert bc3._battle_turns == 1

    # 4. Solo Lv12 Ness prefers Hamburger over Lifeup alpha for moderate damage to preserve PP.
    ram_heal = _make_battle_wram(
        level=12, hp=65, max_hp=120, pp=25, max_pp=35, items=(ITEM_HAMBURGER,),
        enemies=[(1, 94, 94, 15), (1, 94, 94, 15)],
    )
    bc4 = BattleController()
    assert bc4._choose_intent(ram_heal, observe(ram_heal)) == ("item", ITEM_HAMBURGER)

    # 5. Titanic Ant at >=10 PP casts PSI Rockin' alpha; _best_lifeup gates on pp_target.
    ram_ant = _make_battle_wram(level=8, hp=77, max_hp=77, pp=15, max_pp=27, battle_group=450, enemies=[(ENEMY_TITANIC_ANT, 235, 235, 10)])
    bc5 = BattleController()
    assert bc5._choose_intent(ram_ant, observe(ram_ant)) == ("psi", PSI_ROCKIN_ALPHA)

    # 6. Mushroomized Ness never casts self-lethal PSI Rockin' alpha and flees multi-enemy packs.
    buf_mush = bytearray(_make_battle_wram(level=12, hp=108, max_hp=108, pp=20, max_pp=36, enemies=[(7, 80, 80, 10), (9, 60, 60, 8), (9, 60, 60, 8)]))
    buf_mush[ADDR_PARTY_CHARACTERS + 15] = 1  # afflictions[1] = mushroomized
    bc6 = BattleController()
    assert bc6._choose_intent(bytes(buf_mush), observe(bytes(buf_mush))) == ("run", 0)
    # Even after fleeing is exhausted, Mushroomized Ness Bashes instead of self-nuking with PSI Rockin' alpha.
    bc6._run_tries = 20
    assert bc6._choose_intent(bytes(buf_mush), observe(bytes(buf_mush))) == ("bash", 0)

    m_low = PartyMember(slot=0, char_id=1, level=12, exp=0, hp=80, hp_target=80, max_hp=120, pp=10, pp_target=4, max_pp=35, afflictions=(0,) * 7, items=(), equipment=(0,) * 4)
    assert _best_lifeup(m_low) == 0
    m_ok = PartyMember(slot=0, char_id=1, level=12, exp=0, hp=80, hp_target=80, max_hp=120, pp=10, pp_target=5, max_pp=35, afflictions=(0,) * 7, items=(), equipment=(0,) * 4)
    assert _best_lifeup(m_ok) == PSI_LIFEUP_ALPHA
    assert (WIN_GIVE_TARGET, PSI_HEALING_GAMMA, ADDR_RESPAWN_X, ADDR_RESPAWN_Y) == (0x2C, 0x1D, 0x9D1F, 0x9D21)


@pytest.mark.game
def test_pending_interactions_gates_controllable_and_slowest_walking_style_steers_horizontally() -> None:
    buf = _blank_wram()
    gs = ADDR_GAME_STATE
    buf[gs + 122] = 1
    buf[gs + 130 : gs + 132] = (2338).to_bytes(2, "little")
    buf[gs + 134 : gs + 136] = (2631).to_bytes(2, "little")
    buf[gs + 142 : gs + 144] = (10).to_bytes(2, "little")  # WALKING_STYLE::SLOWEST (Lost Underworld)
    buf[gs + 174] = 1
    snap_slow = observe(bytes(buf))
    assert snap_slow.controllable is True
    # SLOWEST (10) must NOT be treated as a ladder/rope — must steer horizontally toward (2304, 2624)
    assert "LEFT" in steer_towards(bytes(buf), snap_slow, 2304, 2624)

    # LADDER (7) and ROPE (8) restrict steering to pure UP/DOWN when abs(dy) > 4
    buf[gs + 142 : gs + 144] = (7).to_bytes(2, "little")
    assert steer_towards(bytes(buf), observe(bytes(buf)), 2304, 2624) == ("UP",)
    buf[gs + 142 : gs + 144] = (8).to_bytes(2, "little")
    assert steer_towards(bytes(buf), observe(bytes(buf)), 2304, 2624) == ("UP",)

    # Pending Receiver Phone call (e.g. Dad's 2-hour call) locks movement in WRAM
    buf[ADDR_PENDING_INTERACTIONS : ADDR_PENDING_INTERACTIONS + 2] = (1).to_bytes(2, "little")
    snap_call = observe(bytes(buf))
    assert snap_call.controllable is False



# ---- Runner survival: retry, wipe recovery, soft grind exit (fake runner, no ROM) ----


class _FakeRunner:
    """Duck-typed EarthBoundRunner for play_route: each step id has a scripted list of reasons."""

    def __init__(self, script: dict[str, list[str]], respawn: tuple[int, int] = (50, 50)) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.respawn = respawn
        self.frame, self.party_wiped = 0, False
        self.unsticks, self.played = 0, []
        self.snap = SimpleNamespace(party=[], cash=0, bank=0, leader_x=0, leader_y=0)

    def play_step(self, step: dict) -> StepOutcome:
        self.frame += 1
        self.played.append(step["id"])
        reason = (self.script.get(step["id"]) or ["goal_met"]).pop(0)
        self.party_wiped = reason == "party_wiped"
        passed = reason not in ("timeout", "party_wiped", "short_inventory")
        return StepOutcome(step["id"], passed, reason, 1, 0, 0, "overworld")

    def _unstick(self, away_from: list[int] | None = None, attempt: int = 1) -> None:
        self.unsticks += 1

    def tick(self, held: tuple[str, ...] = ()) -> None:
        self.played.append(".")

    def _continue_after_wipe(self) -> bool:
        self.party_wiped = False
        self.snap.leader_x, self.snap.leader_y = self.respawn
        return True


def _play(runner: _FakeRunner, route: list[dict]) -> tuple[bool, dict]:
    log: dict = {"retries": 0, "wipe_recoveries": [], "steps": []}
    return play_route(runner, route, log), log


def _st(sid: str, kind: str = "walk", **kw) -> dict:
    return {"id": sid, "kind": kind, **kw}


@pytest.mark.game
def test_play_route_retries_timeouts_and_ok_follows_final_attempt() -> None:
    r = _FakeRunner({"a": ["timeout", "timeout", "arrived"]})
    ok, log = _play(r, [_st("a"), _st("b")])
    assert ok and log["retries"] == 2 and r.unsticks == 2
    assert [(s["id"], s["attempt"]) for s in log["steps"]] == [("a", 1), ("a", 2), ("a", 3), ("b", 1)]

    r = _FakeRunner({"a": ["timeout"] * 3})
    ok, log = _play(r, [_st("a"), _st("b")])
    assert not ok and r.played == ["a", "a", "a"]

    r = _FakeRunner({"a": ["timeout"] * 3})
    ok, log = _play(r, [_st("a", optional=True), _st("b")])
    assert ok and r.played == ["a", "a", "a", "b"]

    for script, kind in ((["timeout"], "death_warp"), (["short_inventory"], "shop")):
        r = _FakeRunner({"a": script})
        ok, log = _play(r, [_st("a", kind)])
        assert not ok and log["retries"] == 0 and r.played == ["a"]


@pytest.mark.game
def test_play_route_rewinds_to_wipe_anchor_with_caps() -> None:
    box = [0, 0, 100, 100]
    route = [_st("far", wipe_resume=[500, 500, 600, 600]), _st("town", wipe_resume=box), _st("road"), _st("grind")]
    r = _FakeRunner({"grind": ["party_wiped", "goal_met"]})
    ok, log = _play(r, route)
    assert ok and r.played == ["far", "town", "road", "grind", "town", "road", "grind"]
    assert log["wipe_recoveries"] == [{"step": "grind", "frame": 4, "respawn": [50, 50], "resumed": "town"}]

    # No level, money or route progress: the first wipe is the baseline, then six more end it.
    r = _FakeRunner({"grind": ["party_wiped"] * 20})
    ok, log = _play(r, route)
    assert not ok and r.played.count("grind") == MAX_WIPES_NO_GAIN + 1
    assert log["wipe_recoveries"][-1]["resumed"] is None

    # Money banked between wipes is progress: the streak restarts, up to the per-run cap.
    class Earning(_FakeRunner):
        def play_step(self, step: dict) -> StepOutcome:
            self.snap.bank += 1
            return super().play_step(step)

    r = Earning({"grind": ["party_wiped"] * 25})
    ok, log = _play(r, route)
    assert ok and len(log["wipe_recoveries"]) == 25
    r = Earning({"grind": ["party_wiped"] * 60})
    ok, log = _play(r, route)
    assert not ok and len(log["wipe_recoveries"]) == MAX_WIPES_PER_RUN

    r = _FakeRunner({"grind": ["party_wiped"]}, respawn=(9999, 9999))
    ok, log = _play(r, route)
    assert not ok and log["wipe_recoveries"][0]["resumed"] is None


class _FakeGrind:
    _ok, _fail, screenshot = EarthBoundRunner._ok, EarthBoundRunner._fail, lambda self, name: None

    def __init__(self, *, level: int, cash: int = 0) -> None:
        self.frame, self.party_wiped, self.ram = 0, False, bytes(_blank_wram())
        self.battle = SimpleNamespace(flee_trash=False)
        self.snap = SimpleNamespace(
            party=[SimpleNamespace(level=level, pp=0, items=(), hp_target=10, max_hp=10, pp_target=0, max_pp=0, afflictions=(0,) * 7)],
            cash=cash, bank=0, leader_x=100, leader_y=100, mode="overworld", controllable=True,
            focus_window=WIN_NONE, party_ids=(1,), party_count=1,
        )

    def tick(self, held: tuple[str, ...] = ()) -> None:
        self.frame += 1
        assert self.frame < 100_000


@pytest.mark.game
def test_grind_soft_exits_and_patrol_cannot_spin_without_ticking() -> None:
    step = {"id": "g", "kind": "grind", "min_level": 12, "min_money": 460, "timeout": 500}
    out = EarthBoundRunner._grind_step(_FakeGrind(level=12), {**step, "soft_after": 200})
    assert (out.passed, out.reason, out.frames) == (True, "soft_money", 200)
    out = EarthBoundRunner._grind_step(_FakeGrind(level=12), step)
    assert (out.passed, out.reason, out.frames) == (True, "soft_timeout", 500)
    out = EarthBoundRunner._grind_step(_FakeGrind(level=12, cash=460), step)
    assert (out.reason, out.frames) == ("lv12", 0)
    out = EarthBoundRunner._grind_step(_FakeGrind(level=11), {**step, "soft_after": 200, "patrol": [[100, 100]]})
    assert (out.passed, out.reason, out.frames) == (False, "timeout", 500)


@pytest.mark.game
def test_watchdog_fires_only_without_progress() -> None:
    resets = []
    r = SimpleNamespace(frame=0, nav=SimpleNamespace(reset=lambda: resets.append(1)))
    r.snap = SimpleNamespace(leader_x=1, leader_y=1, mode="overworld", focus_window=WIN_NONE, party=[], battlers=[])
    for waiting, fires in ((True, False), (False, True)):
        watch, pressed = _Watchdog(limit=100), False
        for r.frame in range(200):
            pressed = watch.filter(r, ("UP",), waiting=waiting) == ("B",) or pressed
        assert pressed is fires
    assert resets


@pytest.mark.game
def test_approach_realigns_then_backs_off_when_nothing_happens() -> None:
    r = SimpleNamespace(frame=0, _appr=None, ram=b"", nav=SimpleNamespace(wp_frame=0, plan_waypoint=lambda *a, **k: None))
    r._escalate_approach = EarthBoundRunner._escalate_approach.__get__(r)
    r.snap = SimpleNamespace(leader_x=86, leader_y=90, leader_dir=2)

    def call(face: int | None) -> tuple[str, ...]:
        held, _ = EarthBoundRunner._approach_and_interact(
            r, 100, 100, npc_id=None, interact_r=20.0, face=face, button="L", wp=None
        )
        r.frame += 1
        return held

    # In range but diagonal: presses that open nothing lean in first, then try the NPC's sides in turn.
    held_log = [call(None) for _ in range(150)]
    assert r._appr.faces == (2, 4, 6, 0) and r._appr.level >= 2
    assert ("RIGHT", "DOWN") in held_log and held_log[-1] == ("DOWN",)
    # Held still while out of range: back away from the target, then wait.
    r._appr, r.snap.leader_y = None, 130
    moves = [call(0) for _ in range(300)]
    assert ("DOWN", "LEFT") in moves and () in moves[240:]


@pytest.mark.game
def test_play_route_delay_at_idles_once_before_the_first_attempt() -> None:
    r = _FakeRunner({"b": ["timeout", "goal_met"]})
    log: dict = {"retries": 0, "wipe_recoveries": [], "steps": []}
    assert play_route(r, [_st("a"), _st("b")], log, delay_at={"b": 3})
    assert r.played == ["a", ".", ".", ".", "b", "b"]


@pytest.mark.game
def test_wipe_replay_does_not_wait_again_for_one_time_goals() -> None:
    seen: list[tuple[str, dict | None]] = []

    class Recorder(_FakeRunner):
        def play_step(self, step: dict) -> StepOutcome:
            seen.append((step["id"], step.get("goal")))
            return super().play_step(step)

    box = [0, 0, 100, 100]
    route = [
        _st("a", wipe_resume=box, goal={"flag": 1, "box": box}),
        _st("chat", "talk", goal={"item": 5, "require_control": True}),
        _st("xp", "grind", min_level=30, min_money=4800),
        _st("rest", "talk", goal={"hp_full": True}),
        _st("b", goal={"flag": 2}),
        _st("boss"),
    ]
    ok, _ = _play(Recorder({"boss": ["party_wiped", "goal_met"]}), route)
    assert ok
    assert seen[6:] == [("a", {"box": box}), ("rest", {"hp_full": True}), ("b", {}), ("boss", None)]


@pytest.mark.game
def test_approach_without_a_live_npc_walks_to_the_route_point() -> None:
    """Shop counter: aligned but just out of range, `to` itself is the target (not 12px past it)."""
    r = SimpleNamespace(frame=0, _appr=None, ram=b"", nav=SimpleNamespace(wp_frame=0, plan_waypoint=lambda *a, **k: None))
    r.snap = SimpleNamespace(leader_x=100, leader_y=108, leader_dir=0)
    held, _ = EarthBoundRunner._approach_and_interact(r, 100, 100, npc_id=None, interact_r=6.0, face=0, button="A", wp=None)
    assert held == ("UP",)


@pytest.mark.game
def test_wipe_replay_gives_up_quietly_on_an_already_passed_step() -> None:
    box = [0, 0, 100, 100]
    r = _FakeRunner({"a": ["goal_met", "timeout", "timeout"], "boss": ["party_wiped", "goal_met"]})
    ok, log = _play(r, [_st("a", wipe_resume=box), _st("boss")])
    assert ok and log["retries"] == 1 and r.played == ["a", "boss", "a", "a", "boss"]


@pytest.mark.game
def test_skipped_conditional_step_still_runs_on_wipe_replay() -> None:
    box = [0, 0, 100, 100]
    r = _FakeRunner({"fm3": ["skipped_flag", "goal_met"], "boss": ["party_wiped", "goal_met"]})
    route = [_st("a", wipe_resume=box), _st("fm3", "talk", goal={"flag": 27}), _st("boss")]
    ok, _ = _play(r, route)
    assert ok and r.played == ["a", "fm3", "boss", "a", "fm3", "boss"]


@pytest.mark.game
def test_magicant_wipe_with_flying_man_reloads_slot1() -> None:
    class _MagRunner(_FakeRunner):
        def __init__(self) -> None:
            super().__init__({"fm_field": ["party_wiped", "arrived"]})
            self.reloads = 0
            self.snap.leader_x, self.snap.leader_y = 5720, 4264
            self.snap.party_ids, self.snap.party_count = (1, 10), 2

        def _gameover_reload_slot1(self, step: dict) -> StepOutcome:
            self.reloads += 1
            self.party_wiped = False
            self.snap.leader_x, self.snap.leader_y = 8076, 9710
            self.snap.party_ids, self.snap.party_count = (1,), 1
            return StepOutcome(step["id"], True, "reloaded_mv0", 10, 8076, 9710, "overworld")

    r = _MagRunner()
    route = [
        _st("ExitThreedDrugstoreMagicant"),
        _st("RecruitFlyingMan1", "talk", goal={"flag": 25}),
        _st("fm_field"),
    ]
    ok, log = _play(r, route)
    assert ok and r.reloads == 1
    assert log["wipe_recoveries"][0]["resumed"] == "ExitThreedDrugstoreMagicant"
    assert r.played == ["ExitThreedDrugstoreMagicant", "RecruitFlyingMan1", "fm_field", "ExitThreedDrugstoreMagicant", "RecruitFlyingMan1", "fm_field"]
