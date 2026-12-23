# Program Status

Last updated: 2026-12-20 for the NES rows. The SNES and solver rows are from
2026-09-01 and were not re-checked; trust each game's `docs/STATUS.md` over them.

Live facts only. Stable rules live in [BENCHMARK_SPEC.md](BENCHMARK_SPEC.md).
Multi-horizon strategy lives in [ROADMAP.md](ROADMAP.md). Solver layer stack
lives in [SOLVER_ARCHITECTURE.md](SOLVER_ARCHITECTURE.md). The full board is
generated in [GAME_MATRIX.md](GAME_MATRIX.md).

## Goal (one sentence)

Produce verified reset-to-ending clears across a broad **NES + SNES** library
and a **reactive game solver** (skills + planning + discovery) that generalizes
to randomizers — starting with RAM-aware skill policies and hardening toward
cleaner runtime classes.

## Flagship results

| Game | Claim | Labels | Evidence |
|------|-------|--------|----------|
| TMNT IV | Continuous Hard power-on → staff/cast credits + final Splinter scene in **01:13:47.558** | Bronze / Clean · M8 (74 damage; 0 life losses; 0 health/iframe assists; 0 RAM writes/state loads; 445 CRC checks, 0 desyncs) | [replay manifest](../snes/tmnt_iv/recordings/tmnt_iv_full_hard_clean.json), [video](../snes/tmnt_iv/recordings/tmnt_iv_full_hard_clean.mp4), [verification](../snes/tmnt_iv/recordings/tmnt_iv_full_hard_clean_verification.json) |
| Great Waldo Search | Continuous power-on → five-scrolls ending | Bronze / Clean · M8 | [video](../snes/great_waldo_search/recordings/great_waldo_search_full_credits.mp4) |
| Super Mario Bros. | Continuous power-on → 8-4 ending, Clean, **21,559f** | Bronze / Clean · M8 | [STATUS](../nes/smb/docs/STATUS.md), [video](../nes/smb/recordings/fullgame_replays/smb_warp_any_percent_poweron.mp4) |
| Super Metroid | Continuous power-on → **Phantoon defeat + basement leave** (KPDR K6, **195,336f** ×2 exact, 2026-08-24); Ice/Wave/Speed are prefix CI; next compose is Gravity | Bronze / Resource-assisted · M5 | [manifest](../snes/super_metroid/recordings/phantoon.json), [STATUS](../snes/super_metroid/docs/STATUS.md), [plan](../snes/super_metroid/docs/plan.md), [assist contract](../snes/super_metroid/docs/ASSIST_CONTRACT.md) |
| Zelda I | Power-on → credits, **312,940f**, every heart container | Bronze / Clean · M8 | [STATUS](../nes/zelda_i/docs/STATUS.md) |
| Super Mario Bros. 3 | Power-on → credits (double whistle), **62,224f** | Bronze / Clean · M8 | [STATUS](../nes/smb3/docs/STATUS.md) |
| Castlevania | Power-on → credits, **69,258f**, no deaths | Bronze / Clean · M8 | [STATUS](../nes/castlevania/docs/STATUS.md) |
| Contra | Power-on → credits (30-life title code), **58,386f** | Bronze / Clean · M8 | [STATUS](../nes/contra/docs/STATUS.md) |
| Punch-Out!! | Power-on → credits, 14–0, **100,105f** | Bronze / Clean · M8 | [STATUS](../nes/punch_out/docs/STATUS.md) |
| Metroid (NES) | Continuous power-on → Mother Brain + escape + ending credits, **143,944f** | Bronze / Clean · M7 | [STATUS](../nes/metroid/docs/STATUS.md), [manifest](../nes/metroid/recordings/metroid_full_clean_power_on.json) |
| SMZ3 | Portal settle → Link's House chest (seed 1337); seed-abstract multi-seed clear **not yet claimed** | Bronze / missile assist on red door · M2→M3 | [STATUS](../snes/smz3/docs/STATUS.md), [plan](../snes/smz3/docs/plan.md) |

TMNT IV is the reference **linear combat** clear. Great Waldo is the **harness
fixture**. SMB is the **platformer** M8. Super Metroid + ALTTP + SMZ3 are the
**solver flagship triangle** (skills substrate + combined randomizer proof).
All **15 of 15 NES games** are now verified at **M7/M8** (6 at M8, 9 at Clean M7 with bit-exact dual-core replay parity). There are no live shuffled-seed S/T claims yet.

## Active near-term trunks

1. **Solver stack (flagship)** — L4 logic-graph solver + seed-robustness harness;
   ground on **sm_rando / alttp_rando** then SMZ3
   ([SOLVER_ARCHITECTURE.md](SOLVER_ARCHITECTURE.md))
2. **sm_rando / alttp_rando** — SM-rando M1 now has a real three-edge
   SolverSession slice, EntryStateCorpus, held-out BC candidate, and fixture
   multi-seed early tip S/T dry-run (ship→morph, 3/3 claimable); shuffled-seed
   live S/T remains open. ALTTP-rando remains at its boot/graph rung.
3. **Super Metroid** (M5) — Phantoon tip green; Gravity on that tip toward ending
4. **ALTTP / Zelda 3** (M1) — open beyond title→castle; dungeon/item capability edges
5. **SMZ3** (M2→M3) — longer one-bot segments; multi-seed after single-game patterns
6. **Final Fight** (M3) — generalize the TMNT combat stack toward a continuous clear
7. **Magical Quest** (M2) / **Joe & Mac** (M2) — first natural-entry platformer segments
8. **NES parallel** — **15 / 15 verified at M7/M8** (6 at M8, 9 at Clean M7 awaiting M8 audiovisual capture): see
   [NES library M7/M8 status](#nes-games-still-short-of-m8)

Also: Super Double Dragon (M3) and Rival Turf (M2) in parallel with Final Fight.

Battle Clash remains `blocked: infrastructure` (no Super Scope injection).

## Immediate next actions

| Priority | Work |
|----------|------|
| Solver | S/T harness + SeedCampaignRunner landed; first consumer sm_rando early tip dry-run; next alttp_rando / SMZ3 multi-seed |
| sm_rando | Fixture multi-seed ship→morph S/T dry-run published; live/patched generator next |
| alttp_rando | M1 seed ROM boot; bind house→uncle; `play --vanilla` for opening practice |
| Super Metroid | Gravity on the Phantoon tip (`rr-kw8t`); prefix Chip only under Sync |
| ALTTP | Sword/uncle and early dungeon/overworld skills with capability edges |
| SMZ3 | Longer one-bot SM or Z3 segment + video; multi-seed after single-game rungs |
| Final Fight | Natural-entry hardening + Stage 3 continuity → chain toward continuous dry-run |
| Magical Quest / Joe & Mac | First reliable room/segment clears with natural entry |
| NES | 15 / 15 verified at M7/M8; encode M8 audiovisual captures for the 9 Clean M7 titles |
| Hygiene | Regenerate matrix + update local `STATUS.md` after every verified advance |
| Assists | Explicit `ASSIST_CONTRACT.md` before any assisted published result |

## NES library foothold

Platform ROM storage: `roms/Nintendo/NES/` (SNES also at
`roms/Nintendo/SNES` → `roms/Super Nintendo`). NES is a first-class parallel
track under the same M0–M8 ladder — see [ROADMAP.md](ROADMAP.md).

### NES games still short of M8

At M8 (6): SMB, SMB3, Zelda I, Castlevania, Contra, Punch-Out.
At verified **Clean M7** (9 — cold power-on, 0 RAM writes, 0 mid-run loads, dual-core `fceumm` parity confirmed; M8 audiovisual capture remaining):

| Game | Gate | What is proven | Next |
|------|------|----------------|------|
| [DuckTales](../nes/ducktales/docs/STATUS.md) | M7 | Power-on → ending credits, **42,764f** (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [Super Mario Bros. 2](../nes/smb2/docs/STATUS.md) | M7 | Power-on → Wart + ending credits, **56,461f** (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [TMNT](../nes/tmnt_i/docs/STATUS.md) | M7 | Power-on → Shredder + ending, **89,715f**, 0 deaths, all 4 turtles alive (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [Metroid](../nes/metroid/docs/STATUS.md) | M7 | Power-on → Mother Brain + escape + ending, **143,944f** (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [Mega Man 2](../nes/mega_man_2/docs/STATUS.md) | M7 | Power-on → Wily + ending credits, **147,577f** (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [TMNT II](../nes/tmnt_ii/docs/STATUS.md) | M7 | Power-on → Shredder + ending, **139,538f** (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [TMNT III](../nes/tmnt_iii/docs/STATUS.md) | M7 | Power-on → Super Shredder + ending, **198,274f**, 0 deaths (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [Kirby's Adventure](../nes/kirby_adventure/docs/STATUS.md) | M7 | Power-on → Nightmare + ending credits, **388,200f** (Clean, dual-core verified) | Encode M8 audiovisual capture |
| [Zelda II](../nes/zelda_ii/docs/STATUS.md) | M7 | Power-on → all 6 palaces + Great Palace + Thunderbird + Dark Link + ending, **416,228f** (Clean, dual-core verified) | Encode M8 audiovisual capture |

Setup and search speed: [FULL_RUN_PROCESS.md §0](FULL_RUN_PROCESS.md#0-set-up-the-machine-nes).

## Bottlenecks

| Track | Current gate | Blocker |
|-------|--------------|---------|
| **Solver (L4/L3)** | Bounded planner + bindings + SolverSession have one real SM-rando consumer | Second game consumer; online discovery; seed-robust campaign |
| **Single-game rando** | SM-rando M1 vertical slice + held-out BC candidate; ALTTP-rando M1 | Seed ROM integration and S/T early tips |
| Linear combat | Final Fight M3→M4 | Natural-entry and Stage 3 continuity |
| Platforming | Magical Quest / Joe & Mac M2→M3 | First room/segment clears |
| Graph navigation | Super Metroid M5→M6; ALTTP M1 | SM: Gravity on Phantoon; ALTTP: beyond opening |
| Randomizer proof | SMZ3 M2→M3 | Prefer single-game S/T first; then multi-seed SMZ3 |
| Continuous control | F-Zero / Pilotwings M2→M3 | First lap / lesson objective |
| NES library | 6 at M8, 9 at Clean M7 (15 / 15 full-game verified) | M8 audiovisual captures for the 9 M7 games |
| Planning | Harvest M3 (pioneer trunk) | Crop close-loop (money > $100); skill composition / planning stack |

## Capability phase focus

| Phase | Status |
|-------|--------|
| 0 Harness validation | Great Waldo verified; fighters supply match fixtures; NES harness parity (fceumm) |
| 1 Linear full-game clears | TMNT IV done; Final Fight / SDD / Rival Turf in flight; NES Contra and Punch-Out!! done (M8), TMNT I / II / III at Clean M7 |
| 2 Continuous control | Boot/instrumentation only; Battle Clash blocked |
| 3 Platforming | Magical Quest / Joe & Mac / SMW / DKC instrumented; NES SMB / SMB3 / Castlevania at M8, DuckTales / SMB2 / Mega Man 2 / Kirby's Adventure at Clean M7 |
| 4 Graph exploration | Super Metroid leading (M5); Zelda I done (M8); `snes/alttp/` active (M1); NES Metroid and Zelda II at Clean M7 |
| 5–6 Campaigns / planning | Harvest is the Phase 6 pioneer trunk (M3 calendar done; crop income + skill composition next) |
| 7 Adaptive / randomizer | **Elevated:** sm_rando + alttp_rando M0 scaffolds; SMZ3 remains combined proof |

## Success snapshot (see roadmap for full metrics)

| Metric | Current |
|--------|---------|
| Continuous verified clears (M8) | 8 (SNES: TMNT IV, Great Waldo Search; NES: SMB, SMB3, Zelda I, Castlevania, Contra, Punch-Out!!) |
| Games at M7+ | 17 (8 at M8 + 9 Clean M7 NES titles with dual-core parity confirmed); Super Metroid at M5 |
| Seed-robust S/T claims | **0** live shuffled-seed (sm_rando fixture dry-run exists) |
| Shared packages with ≥2 consumers | `retro_harness` core + `platformer` / `fighters` / `adventure` subdomains |
| Preferred publication class | Clean; assists only with contracts |

## Directory name authority

| Use | Do not use |
|-----|------------|
| `snes/super_metroid/` | `super_metroid_rl/` |
| `snes/SMW/` | `super_mario_bros/` for Super Mario World |
| `nes/smb/` / `nes/smb3/` | NES Super Mario Bros. / Super Mario Bros. 3 |
| `snes/harvest/` | — |
| `snes/alttp/` | — |
| `snes/smz3/` | — |
| `snes/sm_rando/` | — |
| `snes/alttp_rando/` | — |
| `nes/tmnt_i/` … `snes/tmnt_iv/`, `nes/zelda_i/`, `nes/zelda_ii/` | — |

## Next documentation / tooling checks

```bash
uv run python docs/generate_game_matrix.py
uv run pytest tests/test_docs.py -q
```
