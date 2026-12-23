"""Parallel beam-search circuit solver for Mike Tyson's Punch-Out!! (NES).

Produces pure Clean NES controller tapes ``(N, 9)`` starting from cold
power-on (``retro.State.NONE``) with zero RAM writes and zero state loads
during replay.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from punch_out.menus import boot_to_level1_script
from punch_out.paths import GAME, GAME_DIR
from punch_out.ram import (
    ADDR_CLOCK_MIN,
    ADDR_CLOCK_ON,
    ADDR_CLOCK_SEC,
    ADDR_CLOCK_TENTHS,
    ADDR_FIGHT_FLAG,
    ADDR_FIGHT_STARTED,
    ADDR_HEALTH,
    ADDR_HEARTS_ONES,
    ADDR_HEARTS_TENS,
    ADDR_KNOCKDOWN,
    ADDR_MAC_ACTION,
    ADDR_OPP_ACTION,
    ADDR_OPP_HEALTH,
    ADDR_OPP_ID,
    ADDR_OPP_TYPE,
    ADDR_ROUND,
    ADDR_STARS_RAW,
    FIGHT_BETWEEN,
    FIGHT_IN_RING,
    is_level1_ready,
    is_match_live,
)
from retro_harness.nes import nes_action, nes_idle_action
from retro_harness.search import (
    NesFastFactory,
    beam_search,
    chord,
    read_ram,
)

# Confirmed additional RAM addresses (MTPO NES)
ADDR_MAC_KD_ROUND = 0x03D0
ADDR_OPP_KD_TOTAL = 0x03D1
ADDR_OPP_KD_FLAG = 0x03D2
ADDR_OPP_STATE = 0x0090

# Layer-dedup RAM addresses for beam_search speed & diversity
PUNCHOUT_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_OPP_ID,
    ADDR_FIGHT_FLAG,
    ADDR_ROUND,
    ADDR_HEALTH,
    ADDR_OPP_HEALTH,
    ADDR_MAC_ACTION,
    ADDR_OPP_ACTION,
    ADDR_OPP_STATE,
    ADDR_STARS_RAW,
    ADDR_HEARTS_TENS,
    ADDR_HEARTS_ONES,
    ADDR_OPP_KD_TOTAL,
    ADDR_MAC_KD_ROUND,
    0x0053,  # Mac action timer
    0x0091,  # Opp timer / substate
    0x0092,
)

OPPONENTS: tuple[tuple[int, str, str, str], ...] = (
    (0, "glass_joe", "Glass Joe", "minor"),
    (1, "von_kaiser", "Von Kaiser", "minor"),
    (2, "piston_honda_1", "Piston Honda 1", "minor"),
    (3, "don_flamenco_1", "Don Flamenco 1", "major"),
    (4, "king_hippo", "King Hippo", "major"),
    (5, "great_tiger", "Great Tiger", "major"),
    (6, "bald_bull_1", "Bald Bull 1", "major"),
    (7, "piston_honda_2", "Piston Honda 2", "world"),
    (8, "soda_popinski", "Soda Popinski", "world"),
    (9, "bald_bull_2", "Bald Bull 2", "world"),
    (10, "don_flamenco_2", "Don Flamenco 2", "world"),
    (11, "mr_sandman", "Mr. Sandman", "world"),
    (12, "super_macho_man", "Super Macho Man", "world"),
    (13, "mike_tyson", "Mike Tyson", "dream"),
)

# 4-frame chords: every impulse action ends with idle so consecutive chunks
# always create clean rising edges (critical for NES Punch-Out dodges/jabs).
# Two consecutive "D/D/-/-" chunks produce D/D/-/-/D/D which triggers duck (mac_act=14).
CHORDS_4F: tuple[str, ...] = (
    "U+B/U+B/-/-",
    "U+A/U+A/-/-",
    "B/B/-/-",
    "A/A/-/-",
    "ST/ST/-/-",
    "-",
    "L/L/L/-",
    "R/R/R/-",
    "D/D/D/D",
    "D/D/-/-",
)

# Finer 3-frame chords for high-speed / tight-window bosses (Macho Man, Tyson, etc.)
# Two consecutive "D/-/-" chunks produce D/-/-/D/-/- which triggers duck (mac_act=14).
CHORDS_3F: tuple[str, ...] = (
    "U+B/U+B/-",
    "U+A/U+A/-",
    "B/B/-",
    "A/A/-",
    "ST/ST/-",
    "-",
    "L/L/-",
    "R/R/-",
    "D/D/D",
    "D/-/-",
)


def _mac_action_group(mac_act: int) -> int:
    """Coarse 8-bucket Mac combat posture so no action family starves another."""
    if mac_act <= 2:
        return 0  # idle / ready
    if mac_act in (5, 6):
        return 1  # dodge left
    if mac_act in (3, 4):
        return 2  # dodge right
    if mac_act in (7, 8, 14):
        return 3  # block / duck
    if mac_act == 12:
        return 4  # left face jab
    if mac_act == 11:
        return 5  # right face jab
    if mac_act in (9, 10):
        return 6  # body blows
    return 7  # star punch / special / hit recovery


def _stars_from_bytes(ram: bytes) -> int:
    raw = ram[ADDR_STARS_RAW]
    return max(0, raw - 0x40) if raw >= 0x40 else raw


def _hearts_from_bytes(ram: bytes) -> int:
    return ram[ADDR_HEARTS_TENS] * 10 + ram[ADDR_HEARTS_ONES]


def is_active_combat(ram: bytes | np.ndarray) -> bool:
    """True when Mac and opponent are both standing in-ring with live clock."""
    return (
        int(ram[ADDR_FIGHT_FLAG]) == FIGHT_IN_RING
        and int(ram[ADDR_CLOCK_ON]) == 1
        and int(ram[ADDR_KNOCKDOWN]) == 0
        and int(ram[ADDR_HEALTH]) > 0
        and int(ram[ADDR_OPP_HEALTH]) > 0
    )


def eval_kd_stage(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Picklable beam-search evaluator aiming for next knockdown or bout win."""
    target_opp = ctx["target_opp_id"]
    start_opp_hp = ctx["start_opp_hp"]
    start_mac_hp = ctx["start_mac_hp"]
    start_opp_kd = ctx["start_opp_kd"]
    start_mac_kd = ctx["start_mac_kd"]
    start_round = ctx["start_round"]
    allow_mac_kd = ctx.get("allow_mac_kd", False)
    star_weight = ctx.get("star_weight", 25.0)
    dmg_taken_weight = ctx.get("dmg_taken_weight", 14.0)
    dmg_dealt_weight = ctx.get("dmg_dealt_weight", 22.0)
    require_star_or_kd = ctx.get("require_star_or_kd", False)

    opp_id = ram[ADDR_OPP_ID]
    fight = ram[ADDR_FIGHT_FLAG]
    kd = ram[ADDR_KNOCKDOWN]
    rnd = ram[ADDR_ROUND]
    mac_hp = ram[ADDR_HEALTH]
    opp_hp = ram[ADDR_OPP_HEALTH]
    mac_act = ram[ADDR_MAC_ACTION]
    opp_kd = ram[ADDR_OPP_KD_TOTAL]
    mac_kd = ram[ADDR_MAC_KD_ROUND]
    h = _hearts_from_bytes(ram)
    s = _stars_from_bytes(ram)

    # Check immediate bout victory (opp_id changed, e.g. incremented to next fighter)
    if opp_id != target_opp:
        return 10000.0 - frame * 0.05, ("win", opp_id), True, False

    # Check Mac knockdown / TKO loss
    mac_down = (mac_hp == 0 and fight == FIGHT_IN_RING) or (mac_kd > start_mac_kd)
    if mac_kd >= 3:
        return -10000.0, None, False, True
    if mac_down and not allow_mac_kd:
        return -5000.0, None, False, True

    # Check opponent knockdown (goal of this combat stage!)
    # On Bald Bull 2 (require_star_or_kd=True), normal punches briefly touch
    # opp_hp==0 without knocking him down (he refills to 8), so require an
    # actual opp_kd increment (Star Punch or Bull Charge counter)!
    if require_star_or_kd:
        got_kd = opp_kd > start_opp_kd
    else:
        got_kd = (opp_hp == 0 and fight == FIGHT_IN_RING) or (opp_kd > start_opp_kd)
    if got_kd:
        score = (
            3000.0
            + (opp_kd - start_opp_kd) * 1000.0
            + mac_hp * 5.0
            + s * star_weight
            - max(0, start_mac_hp - mac_hp) * dmg_taken_weight
            - frame * 0.5
        )
        return score, ("kd", opp_kd, mac_hp // 16), True, False

    # Round ended before knockdown (e.g. clock hit 3:00 -> between rounds)
    if fight == FIGHT_BETWEEN and rnd >= start_round:
        dmg_dealt = max(0, start_opp_hp - opp_hp)
        dmg_taken = max(0, start_mac_hp - mac_hp)
        score = (
            dmg_dealt * dmg_dealt_weight
            - dmg_taken * dmg_taken_weight
            + s * star_weight
            - 200.0
            - frame * 0.05
        )
        # Keep alive so outer loop can advance round if all nodes reach between-rounds
        return score, ("between", rnd, mac_hp // 16), False, False

    # Active combat shaping
    dmg_dealt = start_opp_hp - opp_hp
    dmg_taken = max(0, start_mac_hp - mac_hp)

    # Positive survival progress (+frame * 0.05) ensures defensive/waiting
    # phases advance forward in time instead of freezing at step 1, while
    # damage (+22/hp) and knockdowns (+3000 - frame*0.2) still drive fast KOs.
    score = (
        dmg_dealt * dmg_dealt_weight
        - dmg_taken * dmg_taken_weight
        + s * star_weight
        - (mac_kd - start_mac_kd) * 1800.0
        + frame * 0.05
    )

    # Penalize pink tired state (h == 0) only; low non-zero hearts (e.g. 1..5)
    # are normal during bait-and-counter fights like Don Flamenco.
    if h == 0:
        score -= 160.0

    # Small tie-breaker for active opponent interaction (e.g. baiting guard/windup)
    # while keeping passive idle branches alive via opp_state bucketing.
    opp_state = ram[ADDR_OPP_STATE]
    if opp_state not in (0, 1, 24):
        score += 1.5

    # Preserve star-punch animations in flight so spending a star is never penalized,
    # and give extra reward on Bald Bull 2 where stars/counters are mandatory.
    grp = _mac_action_group(mac_act)
    if grp == 7:
        score += star_weight + (40.0 if require_star_or_kd else 12.0)
    elif require_star_or_kd and s > 0:
        score += 20.0 * s

    # Posture-diverse bucketing per (opp_hp_bin, stars, opp_state):
    # finer 6-HP bins + star presence prevent chip-damage branches from evicting
    # star-earning or fast-combo branches.
    if grp in (1, 2):  # dodge L / R: keep fresh (<=14) and mid/late (>14)
        sub = 0 if ram[0x0053] <= 14 else 1
    elif grp == 3:  # block (7/8) vs duck (14)
        sub = 1 if mac_act == 14 else 0
    else:
        sub = 0
    bucket = (
        opp_hp // 6,
        min(s, 3),
        opp_state,
        grp,
        sub,
    )
    return score, bucket, False, False


def _step_and_record(env: Any, action: np.ndarray, log: list[np.ndarray]) -> np.ndarray:
    arr = np.asarray(action, dtype=np.int8)
    env.em.set_button_mask(arr)
    env.em.step()
    log.append(arr)
    return arr


def record_cold_boot_to_bout0(env: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Cold power-on (State.NONE) -> Bout 0 (Glass Joe) clock live."""
    obs, _ = env.reset()
    actions: list[np.ndarray] = []
    idle = chord("-", system="nes")
    act_start = chord("ST", system="nes")

    # Pulse START quickly through title, circuit card, and Glass Joe pre-fight dialogue;
    # hold idle once Mac is standing in-ring waiting for the bell.
    boot_frames = 0
    wait_frames = 0
    for f in range(2500):
        ram = env.get_ram()
        if is_match_live(ram):
            break
        in_ring = int(ram[ADDR_FIGHT_FLAG]) == FIGHT_IN_RING and int(ram[ADDR_HEALTH]) > 0
        if in_ring:
            act = idle
            wait_frames += 1
        else:
            act = act_start if (f % 4) < 2 else idle
            boot_frames += 1
        obs, _, _, _, _ = env.step(act)
        actions.append(act)

    ram = env.get_ram()
    info = {
        "boot_frames": boot_frames,
        "wait_frames": wait_frames,
        "total_frames": len(actions),
        "opp_id": int(ram[ADDR_OPP_ID]),
        "opp_type": int(ram[ADDR_OPP_TYPE]),
        "mac_hp": int(ram[ADDR_HEALTH]),
        "opp_hp": int(ram[ADDR_OPP_HEALTH]),
        "match_live": is_match_live(ram),
    }
    return np.stack(actions, axis=0).astype(np.int8), info


def advance_non_combat(
    env: Any,
    target_opp_id: int,
    *,
    max_frames: int = 3500,
    is_final_boss: bool = False,
) -> tuple[np.ndarray, str]:
    """Fast-forward non-combat frames (KD count, getup, between rounds, victory).

    Returns ``(actions, status)`` where ``status`` is one of:
    - ``"combat"``: back in active combat for ``target_opp_id``
    - ``"won"``: ``opp_id`` changed (or final boss defeated)
    - ``"lost"``: Mac lost the bout (3 KDs or loss/continue screen)
    - ``"timeout"``: hit ``max_frames``
    """
    actions: list[np.ndarray] = []
    idle = chord("-", system="nes")
    act_a = chord("A", system="nes")
    act_b = chord("B", system="nes")
    act_start = chord("ST", system="nes")
    act_select = chord("SE", system="nes")

    getup_g = 0
    between_t = 0
    opp_down_t = 0
    saw_opp_zero_in_final = False
    final_zero_frames = 0

    for f in range(max_frames):
        ram = read_ram(env)
        opp_id = ram[ADDR_OPP_ID]
        fight = ram[ADDR_FIGHT_FLAG]
        kd = ram[ADDR_KNOCKDOWN]
        mac_hp = ram[ADDR_HEALTH]
        opp_hp = ram[ADDR_OPP_HEALTH]
        mac_kd = ram[ADDR_MAC_KD_ROUND]
        opp_kd = ram[ADDR_OPP_KD_TOTAL]
        clk = ram[ADDR_CLOCK_ON]

        # Win check: opp_id changed!
        if opp_id != target_opp_id:
            arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
            return arr, "won"

        # Final boss (Mike Tyson, opp_id == 13) win check:
        # After beating Tyson, opp_id may stay 13 or transition to credits/ending.
        if is_final_boss:
            if opp_hp == 0 and (opp_kd >= 1 or kd != 0):
                saw_opp_zero_in_final = True
            if saw_opp_zero_in_final and opp_hp == 0:
                final_zero_frames += 1
                # Victory celebration / ending transition after KO or 3-KD TKO
                if (opp_kd >= 3 and fight == FIGHT_BETWEEN and final_zero_frames > 120) or final_zero_frames > 900:
                    arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
                    return arr, "won"
            elif opp_hp > 0:
                final_zero_frames = 0

        # Active combat resumed!
        if is_active_combat(ram):
            arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
            return arr, "combat"

        # Loss detection: Mac got 3 KDs in round and fight left ring, or game returned to menu
        if mac_kd >= 3 and fight != FIGHT_IN_RING and f > 60:
            arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
            return arr, "lost"
        if ram[ADDR_FIGHT_STARTED] == 0 and f > 300:
            # Check if we went to title/loss screen vs ending
            arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
            return arr, ("won" if (is_final_boss and saw_opp_zero_in_final) else "lost")

        # Choose deterministic non-combat input
        if mac_hp == 0 and fight == FIGHT_IN_RING:
            # Mac knocked down: A,A,idle,B,B,idle getup mash
            m = getup_g % 6
            getup_g += 1
            if m in (0, 1):
                btn = act_a
            elif m in (3, 4):
                btn = act_b
            else:
                btn = idle
            opp_down_t = 0
            between_t = 0
        elif fight != FIGHT_IN_RING:
            # Between rounds or post-bout cutscene:
            # Tap SELECT early in between-rounds to heal Mac (works once per bout),
            # then pulse START / A to advance!
            between_t += 1
            if 10 <= between_t <= 50 and (between_t % 4 < 2):
                btn = act_select
            elif (between_t % 10) in (0, 1):
                btn = act_start
            elif (between_t % 10) in (5, 6):
                btn = act_a
            else:
                btn = idle
            getup_g = 0
            opp_down_t = 0
        elif opp_hp == 0:
            # Opponent knocked down, watching count
            opp_down_t += 1
            # Wait quietly during count; if count finished (>240f), pulse START/A promptly
            if opp_down_t > 240 and (opp_down_t % 10) < 2:
                btn = act_start
            elif opp_down_t > 240 and (opp_down_t % 10) in (5, 6):
                btn = act_a
            else:
                btn = idle
            getup_g = 0
            between_t = 0
        else:
            # Pre-bell or round start animation (clock not yet on)
            btn = idle
            getup_g = 0
            between_t = 0
            opp_down_t = 0

        _step_and_record(env, btn, actions)

    arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
    return arr, "timeout"


def advance_to_next_bout(
    env: Any,
    next_opp_id: int,
    *,
    max_frames: int = 4000,
) -> tuple[np.ndarray, bool]:
    """Advance past victory / newspaper / championship belt into next bout live."""
    actions: list[np.ndarray] = []
    idle = chord("-", system="nes")
    act_start = chord("ST", system="nes")
    act_a = chord("A", system="nes")

    for f in range(max_frames):
        ram = read_ram(env)
        if ram[ADDR_OPP_ID] == next_opp_id and is_active_combat(ram):
            arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
            return arr, True

        # Wait quietly once in ring waiting for bell; otherwise pulse START / A
        if ram[ADDR_OPP_ID] == next_opp_id and ram[ADDR_FIGHT_FLAG] == FIGHT_IN_RING and ram[ADDR_HEALTH] > 0:
            btn = idle
        else:
            m = f % 8
            if m in (0, 1):
                btn = act_start
            elif m in (4, 5):
                btn = act_a
            else:
                btn = idle
        _step_and_record(env, btn, actions)

    arr = np.stack(actions, axis=0) if actions else np.zeros((0, 9), dtype=np.int8)
    return arr, False


@dataclass
class BoutConfig:
    chunk: int = 4
    width: int = 28
    max_steps_per_stage: int = 400
    max_per_bucket: int = 1
    chords: tuple[str, ...] = CHORDS_4F
    star_weight: float = 45.0
    dmg_taken_weight: float = 14.0
    dmg_dealt_weight: float = 34.0
    allow_mac_kd: bool = False
    require_star_or_kd: bool = False


def default_bout_config(opp_id: int) -> BoutConfig:
    """Per-opponent search tuning (all generic, zero hardcoded frame scripts)."""
    if opp_id == 9:  # Bald Bull 2: needs Star Punch or Bull Charge counter to KD
        return BoutConfig(
            chunk=4,
            width=32,
            max_steps_per_stage=450,
            star_weight=60.0,
            dmg_dealt_weight=34.0,
            require_star_or_kd=True,
        )
    if opp_id in (11, 12):  # Mr. Sandman, Super Macho Man
        return BoutConfig(
            chunk=4,
            width=32,
            max_steps_per_stage=450,
            chords=CHORDS_4F,
            dmg_taken_weight=18.0,
            dmg_dealt_weight=38.0,
            star_weight=50.0,
        )
    if opp_id == 13:  # Mike Tyson
        return BoutConfig(
            chunk=4,
            width=32,
            max_steps_per_stage=450,
            chords=CHORDS_4F,
            dmg_taken_weight=20.0,
            dmg_dealt_weight=38.0,
            star_weight=55.0,
        )
    return BoutConfig()


def solve_bout(
    env: Any,
    factory: NesFastFactory,
    opp_id: int,
    *,
    jobs: int = 0,
    config: BoutConfig | None = None,
    max_stages: int = 20,
    verbose: bool = True,
) -> tuple[bool, np.ndarray, dict[str, Any]]:
    """Solve one bout from active combat start until bout victory (opp_id advances).

    Returns ``(won, actions_array, report_dict)`` and leaves ``env`` at the exact
    post-bout state produced by replaying ``actions_array``.
    """
    cfg = config or default_bout_config(opp_id)
    is_final = opp_id == 13
    t0 = time.monotonic()
    chunks: list[np.ndarray] = []
    stage_logs: list[dict[str, Any]] = []
    won = False
    outcome = "timeout"

    for stage_idx in range(max_stages):
        # Step A: fast-forward any non-combat (KD count, getup, between rounds)
        ff_actions, ff_status = advance_non_combat(
            env, opp_id, max_frames=3500, is_final_boss=is_final
        )
        if len(ff_actions) > 0:
            chunks.append(ff_actions)

        if ff_status == "won":
            won = True
            outcome = "won"
            break
        if ff_status == "lost":
            outcome = "lost"
            break
        if ff_status == "timeout":
            outcome = "ff_timeout"
            break

        # Now in active combat! Snapshot state for beam search
        stage_state = env.em.get_state()
        ram0 = read_ram(env)
        start_opp_hp = ram0[ADDR_OPP_HEALTH]
        start_mac_hp = ram0[ADDR_HEALTH]
        start_opp_kd = ram0[ADDR_OPP_KD_TOTAL]
        start_mac_kd = ram0[ADDR_MAC_KD_ROUND]
        start_rnd = ram0[ADDR_ROUND]
        clk_str = f"R{start_rnd} {ram0[ADDR_CLOCK_MIN]}:{ram0[ADDR_CLOCK_SEC]}{ram0[ADDR_CLOCK_TENTHS]}"

        if verbose:
            print(
                f"  [opp {opp_id} stage {stage_idx}] {clk_str} "
                f"mac={start_mac_hp} opp={start_opp_hp} okd={start_opp_kd} mkd={start_mac_kd} "
                f"stars={_stars_from_bytes(ram0)} hearts={_hearts_from_bytes(ram0)}",
                flush=True,
            )

        # Try clean beam search first; if frontier dies or no progress, retry wider / allow_mac_kd
        attempts = [
            (cfg.chunk, cfg.width, cfg.chords, cfg.max_steps_per_stage, cfg.allow_mac_kd),
            (4, max(cfg.width + 4, 22), CHORDS_4F, max(cfg.max_steps_per_stage, 450), True),
        ]
        res = None
        for att_i, (att_chunk, att_width, att_chords, att_steps, att_allow_kd) in enumerate(attempts):
            user_ctx = {
                "target_opp_id": opp_id,
                "start_opp_hp": start_opp_hp,
                "start_mac_hp": start_mac_hp,
                "start_opp_kd": start_opp_kd,
                "start_mac_kd": start_mac_kd,
                "start_round": start_rnd,
                "allow_mac_kd": att_allow_kd,
                "star_weight": cfg.star_weight,
                "dmg_taken_weight": cfg.dmg_taken_weight,
                "dmg_dealt_weight": cfg.dmg_dealt_weight,
                "require_star_or_kd": cfg.require_star_or_kd,
            }
            res = beam_search(
                stage_state,
                factory,
                eval_kd_stage,
                att_chords,
                system="nes",
                chunk=att_chunk,
                width=att_width,
                max_steps=att_steps,
                jobs=jobs,
                user_ctx=user_ctx,
                early_check_every=1,
                stop_on_first=True,
                max_per_bucket=cfg.max_per_bucket,
                dedup_addrs=PUNCHOUT_DEDUP_ADDRS,
                dedup_scope="layer",
                log_every=50 if verbose else 0,
            )
            if res.found or (res.frames > 0 and res.best_score > -1000.0):
                break
            if verbose:
                print(
                    f"  [opp {opp_id} stage {stage_idx}] attempt {att_i} stalled "
                    f"(found={res.found} score={res.best_score:.1f} frames={res.frames}); retrying wider...",
                    flush=True,
                )

        assert res is not None
        if len(res.actions) == 0:
            outcome = "beam_empty"
            break

        # Replay chosen actions on main env to stay 100% deterministic & synced
        env.em.set_state(stage_state)
        for row in res.actions:
            env.em.set_button_mask(row)
            env.em.step()
        chunks.append(res.actions)

        ram1 = read_ram(env)
        stage_info = {
            "stage": stage_idx,
            "found": res.found,
            "frames": int(len(res.actions)),
            "elapsed_s": round(res.elapsed_s, 2),
            "best_score": round(res.best_score, 1),
            "mac_hp": f"{start_mac_hp}->{ram1[ADDR_HEALTH]}",
            "opp_hp": f"{start_opp_hp}->{ram1[ADDR_OPP_HEALTH]}",
            "opp_kd": f"{start_opp_kd}->{ram1[ADDR_OPP_KD_TOTAL]}",
            "mac_kd": f"{start_mac_kd}->{ram1[ADDR_MAC_KD_ROUND]}",
            "opp_id_after": int(ram1[ADDR_OPP_ID]),
            "round_after": int(ram1[ADDR_ROUND]),
        }
        stage_logs.append(stage_info)
        if verbose:
            print(
                f"  [opp {opp_id} stage {stage_idx} DONE] found={res.found} "
                f"f={len(res.actions)} dt={res.elapsed_s:.1f}s "
                f"mac={stage_info['mac_hp']} opp={stage_info['opp_hp']} "
                f"okd={stage_info['opp_kd']} mkd={stage_info['mac_kd']} "
                f"opp_id={ram1[ADDR_OPP_ID]}",
                flush=True,
            )

        if ram1[ADDR_OPP_ID] != opp_id:
            won = True
            outcome = "won"
            break

    total_actions = (
        np.concatenate(chunks, axis=0).astype(np.int8)
        if chunks
        else np.zeros((0, 9), dtype=np.int8)
    )
    ram_end = read_ram(env)
    report = {
        "opp_id": opp_id,
        "won": won,
        "outcome": outcome,
        "frames": int(len(total_actions)),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "final_opp_id": int(ram_end[ADDR_OPP_ID]),
        "final_round": int(ram_end[ADDR_ROUND]),
        "final_mac_hp": int(ram_end[ADDR_HEALTH]),
        "final_opp_hp": int(ram_end[ADDR_OPP_HEALTH]),
        "final_opp_kd": int(ram_end[ADDR_OPP_KD_TOTAL]),
        "stages": stage_logs,
    }
    return won, total_actions, report
