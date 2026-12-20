# Status

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Full-game Clean Bronze clear from cold power-on (`retro.State.NONE`) through all 8 Robot Masters + Wily Stages 1–6 to Ending & Staff Credits (`PRESENTED BY CAPCOM U.S.A.`), 147,577 frames (2459.62s), 0 deaths, 0 RAM writes, 0 mid-run state loads; dual-core bit-exact verified on both `stable-retro` and `fceumm_fast_libretro.so`. |
| Last verification | 2026-12-18 |
| Runtime class | Bronze |
| Intervention class | Clean |

## Full-Game M7 Verification

- **Tape**: `recordings/mega_man_2_full_clean_power_on.npz` (`(147577, 9)` `int8`, `tape_sha256: e51f64af1186355f6f353ccc051597507d4949ed2030d4dbe10053aca7c9f69e`)
- **Manifest**: `recordings/mega_man_2_full_clean_power_on.json` (`maturity: M7`, `ending_verified: true`, `ram_writes: 0`, `mid_run_loads: 0`)
- **Final WRAM SHA-256**: `4cb15273fb55affc058c1cc692984ac03ab6b9c74853bcc1f0b6806fcb827fdc`
- **Dual-core parity**: `OK  mega_man_2_full_clean_power_on.npz: 147577 frames, RAM 4cb15273fb55affc on stable-retro (36 s), same on the fast core (8 s); manifest agrees`
- **Ending screenshots**: `recordings/ending_credits.png` (`PRESENTED BY CAPCOM U.S.A.`), `recordings/ending_thank_you.png` (`THANK YOU FOR PLAYING...`), `recordings/ending_helmet.png` (helmet on green hill), `recordings/ending_wily_begging.png` (Dr. Wily surrendering)
- **Final RAM summary**: `prg_bank=13`, `stage_reg=5`, `weapons_mask=0xff`, `items_mask=0x7`, `player_hp=8`, `boss_hp=0`, `lives=4`, `difficulty=NORMAL`

## Per-Stage Splits (Cold Power-On, Normal Mode Any%)

| # | Segment | Stage / Boss | Frames | Duration (s) | End HP | Lives | Weapons / Items |
|---|---------|--------------|--------|--------------|--------|-------|-----------------|
| 00 | `00_boot` | Boot → NORMAL → Stage Select | 462 | 7.70 | 0 | 3 | `0x00` / `0x0` |
| 01 | `01_metal` | Metal Man (Buster) | 7,508 | 125.13 | 28 | 3 | `0x40` / `0x0` |
| 02 | `02_wood` | Wood Man (Metal Blade) | 10,017 | 166.95 | 16 | 3 | `0x44` / `0x0` |
| 03 | `03_air` | Air Man (Leaf Shield) | 11,090 | 184.83 | 8 | 3 | `0x46` / `0x2` |
| 04 | `04_crash` | Crash Man (Air Shooter) | 13,029 | 217.15 | 18 | 3 | `0xc6` / `0x2` |
| 05 | `05_flash` | Flash Man (Metal Blade) | 10,201 | 170.02 | 6 | 3 | `0xe6` / `0x6` |
| 06 | `06_quick` | Quick Man (Time Stopper shaft + Crash Bomber) | 8,860 | 147.67 | 1 | 3 | `0xf6` / `0x6` |
| 07 | `07_bubble` | Bubble Man (Metal Blade) | 8,720 | 145.33 | 2 | 3 | `0xfe` / `0x6` |
| 08 | `08_heat` | Heat Man (Item-2 lava skip + Bubble Lead) → Wily Intro | 12,425 | 207.08 | 28 | 3 | `0xff` / `0x7` |
| 09 | `09_wily1` | Wily Stage 1 — Mecha Dragon (Quick Boomerang) | 9,659 | 160.98 | 28 | 3 | `0xff` / `0x7` |
| 10 | `10_wily2` | Wily Stage 2 — Picopico-kun (Metal Blade) | 8,853 | 147.55 | 28 | 4 | `0xff` / `0x7` |
| 11 | `11_wily3` | Wily Stage 3 — Guts Tank (Quick Boomerang, no damage) | 5,994 | 99.90 | 28 | 4 | `0xff` / `0x7` |
| 12 | `12_wily4` | Wily Stage 4 — Boobeam Trap (exact 7-shot Crash Bomber + Item-1) | 13,357 | 222.62 | 28 | 4 | `0xff` / `0x7` |
| 13 | `13_wily5` | Wily Stage 5 — 8-Boss Rush + Wily Machine 2 (1-shot Atomic Fire P1 + Quick Boomerang P2) | 11,494 | 191.57 | 28 | 4 | `0xff` / `0x7` |
| 14 | `14_wily6` | Wily Stage 6 — Alien (Bubble Lead) → Ending & Staff Credits | 15,908 | 265.13 | 8 | 4 | `0xff` / `0x7` |
| **Total** | | **Full Clean Power-On Clear** | **147,577** | **2,459.62** | **8** | **4** | **`0xff` / `0x7`** |

## Next

Encode M8 audiovisual capture (`docs/plan.md`).
