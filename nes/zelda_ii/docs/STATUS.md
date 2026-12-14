# Status — Zelda II (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M3 |
| Best verified result | Clean isolated segments 3/3: North Palace west exit (`Level1` → `NorthPalaceExit`, 332f) and West Hyrule road → Town of Rauru → Shield spell (`NorthPalaceExit` → `RauruShield`, 2,870f, `$077B == 1`, 0 encounters, full HP 127) |
| Last verification | 2026-12-14 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **segment verified (M3)** |
| Integration | `ZeldaII-Nes` |
| ROM zip | `roms/Nintendo/NES/Zelda II - The Adventure of Link.zip` |
| Checkpoints | `Level1.state`, `NorthPalaceExit.state`, `RauruShield.state` |
| Evidence | [leave_palace.json](../recordings/leave_palace/leave_palace.json), [rauru_shield.json](../recordings/rauru_shield/rauru_shield.json), [t01_2870_clear.png](../recordings/rauru_shield/t01_2870_clear.png) |

## Done

- M0–M1: Directory layout, NES integration (`ZeldaII-Nes`), `scripts/setup_rom.py`, deterministic reset → controllable North Palace (`scripts/boot_probe.py`)
- M2: Research dossier ([dossier.md](dossier.md)) and verified RAM instrumentation ([ram_map.md](ram_map.md), `ram.py`) covering player kinematics, overworld/side-scroll modes, room/area/door transitions, dialogue state, RPG stats/spells/items/crystals, active 6-slot entity/NPC table, and death predicates
- M3: Two repeatable Clean isolated segments (3/3 deterministic passes with hard timeouts):
  - `scripts/run_leave_palace.py --trials 3`: `Level1` → `NorthPalaceExit` (332f, mode `5`, ow `(23, 52)`)
  - `scripts/run_rauru_shield.py --trials 3` (via `retro_harness.segments.run_policy` + `SegmentStore`): `NorthPalaceExit` → West Hyrule road → Town of Rauru → Shield lady invite → Wise Man basement (`area=36`) → Shield spell learned (`$077B == 1`, 2,870f, HP 127)

## Not done

- M4: Natural-entry verification from cold power-on through North Palace exit and Rauru Shield spell (without `Level1` / `NorthPalaceExit` state loads)
- M5+: Exit Rauru → Parapa Cave → Parapa Palace (Candle + Horsehead) and remaining palaces toward Great Palace / Dark Link

## Next

Natural-entry M4 chain from cold power-on → North Palace exit → Rauru Shield spell (`$077B == 1`).
