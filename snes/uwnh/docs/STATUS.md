# Status — Uncharted Waters: New Horizons (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Last verification | 2026-12-23 |
| Runtime class | Bronze |
| Intervention class | Clean |
| Integration | `UnchartedWatersNewHorizons-Snes` |
| ROM zip | `Uncharted Waters - New Horizons.zip` |
| ROM SHA-1 | `c798b09bcc37f71068e6fc711278b7f31a6854ac` |
| Best manifest | `snes/uwnh/recordings/joao_m7_clean_manifest.json` |

João Franco's entire campaign clears in **one unbroken Clean session from
power-on (`--state NONE`) to the Prime Minister ending** (`ENDING_LINES`):
**2,679,212 frames** (1,035 beats across all 12 segments, 2,511.43 s wall time),
**0 RAM writes**, **0 mid-run state loads**, ending at `story=(5, 7)` on
`1528-10-27` with `adventure_fame=40,045`, `gold=88,058`, and verbatim ROM
ending text:
`"I have decided to recommend to His Majesty that you replace me as Prime Minister of Portugal."`

## João, segment by segment

`python -m uwnh campaign joao --list` prints the live version of this table. All
12 segments are `verified=True` in the continuous M7 run:

| Segment | Story | Frames | Beats | End Fame | End Gold | Evidence |
|---------|-------|-------:|------:|---------:|---------:|----------|
| `opening` | power-on → 0.0 | 29,834 | 12 | 0 | 3,260 | Clean unbroken M7 run + ROM test `test_power_on_to_first_report` |
| `ch1` | 0.0 → 1.0 | 13,568 | 5 | 130 | 4,960 | Clean unbroken M7 run (Stonehenge reported in Bordeaux) |
| `fame` | 1.0 → 1.1 | 112,970 | 43 | 3,455 | 78,533 | Clean unbroken M7 run (African discoveries + Mercator contract) |
| `ch2_rescue` | 1.1 → 1.2 | 15,957 | 5 | 3,455 | 77,982 | Clean unbroken M7 run (Kahn duel, Catalina rescue, Prince Alberto) |
| `ch2_trial` | 1.2 → 1.2 | 25,800 | 8 | 4,455 | 77,982 | Clean unbroken M7 run (Duke Franco cleared, Flamberge equipped) |
| `ch2_galeass` | 1.2 → 2.8 | 354,457 | 167 | 10,525 | 155,073 | Clean unbroken M7 run (99/99 Oak Venetian Galeass, 8k fame, Catalina ambush evaded) |
| `ch2_grand_voyage` | 2.8 → 2.8 | 365,025 | 128 | 24,315 | 467,114 | Clean unbroken M7 run (Plate Mail, Americas/SE Asia/Pacific discoveries) |
| `ch3` | 2.8 → 3.2 | 155,397 | 72 | 24,865 | 459,747 | Clean unbroken M7 run (Sapha in Basra, Ali in Istanbul/Lisbon) |
| `ch4_massawa` | 3.2 → 3.6 | 95,983 | 41 | 25,065 | 447,468 | Clean unbroken M7 run (Tafari, Pietro departs for Staff) |
| `ch4_alert` | 3.6 → 3.9 | 115,511 | 27 | 25,065 | 435,020 | Clean unbroken M7 run (Balm restock + calendar-safe Turkish attack wait) |
| `ch4_fleets` | 3.9 → 4.0 | 89,578 | 31 | 30,165 | 455,480 | Clean unbroken M7 run (both Turkish fleets evaded, Staff & Royal Crown) |
| `ch5` | 4.0 → 5.7 + ending | 1,305,132 | 496 | 40,045 | 88,058 | Clean unbroken M7 run (Zipangu, 40k fame, Errol's Plate + Magic Muramasa, Martinez defeated, Prime Minister ending) |

## Key verified mechanics

- **Martinez flagship duel**: `DuelDriver` reads the AI's exact played card type
  by diffing `prev_enemy_hand` vs `curr_enemy_hand` on turns 2–20, paired with
  Oak Venetian Galeass (`99/99`), `Errol's Plate (*)`, `Magic Muramasa (*)`, and
  380+ crew (10/10 Clean win rate across 10 timings).
- **Flee-mode naval battles**: both Turkish fleets and Catalina's Chapter 2
  ambush are evaded cleanly (`NavalBattleTask(mode="flee")` declines enemy duel
  challenges on `pid=0x2C` and escapes via `naval_grid.plan_escape`).
- **Storm & harbor hardening**: both `WorldMapRouteTask` and `VillageDiscoverTask`
  use Balms during storms; 20+ emulator-verified harbor/inlet channel overrides
  (including Madeira and Tokyo Bay `d31`) plus shore-landing and Region/Port List
  guards eliminate dock timeouts.
- **Calendar-accurate waits**: `RestDaysTask` uses real calendar ordinals
  (`datetime.date.toordinal()`) and `story_point`-gated poll loops for Massawa
  Tafari (`3.7`) and Cayenne Rudolph (`5.4`).

## Shared machinery

- Trade loop Athens – Istanbul, one cycle: 29,720 → 33,292 gold in 18,392 frames
  (verified by ROM test `test_trade_loop_profits`).
- Town navigation reads building signs from the live tilemap, for any port.
- Sea routing is A* over a 100-port map, with emulator-verified channel overrides.
- Automated test suite: 147 non-ROM unit tests + 17 ROM tests passing.
- RAM addresses: [ram_map.md](ram_map.md). Commands and traps: [../AGENTS.md](../AGENTS.md).

## Next

See [plan.md](plan.md) (M8 audiovisual capture and the remaining five protagonists).
