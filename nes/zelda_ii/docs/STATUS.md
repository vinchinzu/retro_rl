# Status — Zelda II (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 (Clean full-game completion verified from cold power-on, dual-core parity confirmed) |
| Best verified result | `nes/zelda_ii/recordings/zelda_ii_full_clean_power_on.{npz,json}` — **`416,228f`** (`6,937.13s`), 0 RAM writes, 0 mid-run state loads, legal 9-button NES actions, dual-core parity OK (`stable-retro` 101s & fast core 30s, RAM SHA-256 `074234c1286447c3330826ddf6702348f59425ea38d9d145813b8ec859109691`, tape SHA-256 `f0d65ef8dcd12f615b1588dd9a79c386b61d772114f7b9a3ff1730caee93ca3f`) |
| Ending evidence | `nes/zelda_ii/recordings/ending_credits.png` (`"YOU SAVED HYRULE AND YOU ARE A REAL HERO!"`, `$076C == 4`, `area=62`) and `ending_triforce.png` (`area=61`) |
| Last verification | 2026-12-19 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Integration | `ZeldaII-Nes` |
| ROM zip | `roms/Nintendo/NES/Zelda II - The Adventure of Link.zip` |
| Final state | `world=5, area=62, $076C=4, $0736=5, hp=47, mp=15, lives=1, crystals=0, spells=0xef (7/8 incl. Thunder), items=0xff (8/8), lv=(4,5,6)` |
| Unit tests | `QT_QPA_PLATFORM=offscreen uv run pytest nes/zelda_ii/tests -q` → passing |

## Verified Clean Cold Power-On Campaign Splits

1. `01_rauru_shield` (`6,059f`): North Palace exit → Rauru (**Shield** `$077B=1`)
2. `02_palace1` (`30,977f`): Palace 1 (**Candle**, **Horsehead**, Crystal 1)
3. `03_ruto_jump` (`39,894f`): Ruto (Trophy → **Jump**) + MC #1 (`42,007f`)
4. `04_palace2` (`78,105f`): Palace 2 (**Handy Glove**, **Helmethead** 0-dmg at 3 HP, Crystal 2)
5. `05_hammer` (`110,175f`): Bagu, Saria (**Life**), Death Mountain (**Hammer**, MC #2)
6. `06e_mido_full` (`138,099f`): HC #1, **Downward Thrust**, Medicine, Mido (**Fairy**), full refill
7. `07_palace3` (`169,977f`): Palace 3 (**Raft**, **Rebonack**, Crystal 3) → Island Tunnel → Raft Dock → East Hyrule
8. `08_east_prep` (`192,193f`): Maze Island hidden pits (**MC #3**, **Child**) → Darunia `(3, 33)` (**Reflect**)
9. `09_palace4` (`248,211f`): Palace 4 (**Boots**, **Carock** 0-dmg w/ Reflect, Crystal 4)
10. `10_palace5` (`316,855f`): Palace 5 (**Flute**, **Gooma** 0-dmg w/ Shield, Crystal 5)
11. `11_kasuto_spells` (`343,636f`): New Kasuto (**Spell**, **Magical Key**, **MC #4**) → Old Kasuto (**Thunder**)
12. `12_palace6` (`374,787f`): Palace 6 (**Cross**, Rebonack #1 & #2, **Barba** 0-dmg, Crystal 6 → GP barrier dropped)
13. `13a_great_palace_entry` (`392,215f`): Valley of Death cleared (River Devil Flute + caves) → Great Palace (`world=5, area=0`)
14. `13_great_palace_boss` (`407,860f`): Great Palace `r0→r49→r52` (0 deaths), broke `r52 p1 c7` pillar for **Red Magic Jar (`255 MP`)**, entered Thunderbird room `r53`
15. `13h_tb_win` (`411,038f`): Waited for Thunderbird spawn, cast **Thunder (`255→15 MP`)**, defeated **Thunderbird** (`190→0 HP`, **0 damage**, `hp=47, lives=1`)
16. `13k_dl_win` (`413,558f`): Grabbed Thunderbird key, entered `r54`, defeated **Dark Link** (`8→0 HP`, **0 damage**, `hp=47, lives=1`)
17. `14_ending` (`414,788f`): Triforce of Courage claimed, Zelda awakening (`$076C == 4`, `area=61`)
18. `14_ending_credits` (`416,228f`): `"YOU SAVED HYRULE AND YOU ARE A REAL HERO!"`

## Notes

- Two stale `rec.set_state` probe prefixes discovered during cold power-on bisection (`12q1c→12q1d` and `12t2c→12t2d`) were replaced with exact bit-for-bit (`n_diff == 0`) slices (`R(39) L(59) L+A(28) L(50)` `-645f`, and `-(107) L+A(16) D(20) R(20)` `-162f`, net `-807f`).
- Every `.py` file under `nes/zelda_ii/` is `< 1,000` LOC (`sidescroll.py` trimmed `1,016→980`).
- Scratch debug images and `recordings/stalls/` removed; canonical checkpoints preserved under `nes/zelda_ii/recordings/checkpoints/`.

## Remaining / Optional

- Optional M8 polish: standalone replayable runner script (`campaign.py`), video render, or Fire spell / Attack/Magic/Life maxing speed optimization.
