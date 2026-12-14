# Status: Donkey Kong Country

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention | Clean |

## Verified

- **M8 Full-Game Clean Cold Power-On Clear (`retro.State.NONE`, 0 state loads, 0 RAM writes)** verified **2× bit-exact** in stock `stable-retro` via [`verify_prefix.py`](../verify_prefix.py) (`--record-mp4 --verify-2x`):
  - **188,105 frames (3,135.083s / 52m 15.1s)**, **41/41 segments** exact WRAM parity (`parity=OK` on every segment boundary), **0 deaths** across all 40 stages & bosses (finishing with **14 lives** and **both Kongs alive** on Real Staff Credits `level_id=0x5E`).
  - Tape SHA-256: `6f990dca790418ee...`
  - Final WRAM SHA-256 (2× independent cold power-on replays, bit-exact match): `b586b18550267e140fc216dfab42bf5dd259f6a466bf9f4a0d6e3aeeecb1bf6a`
  - Full video capture (H.264 + AAC, 771 MB): [`recordings/dkc_clean_full_game_m8.mp4`](../recordings/dkc_clean_full_game_m8.mp4)
  - Manifest: [`recordings/dkc_clean_full_game_m8_manifest.json`](../recordings/dkc_clean_full_game_m8_manifest.json)
  - Compressed action tape: [`recordings/dkc_clean_full_game_m8_tape.npz`](../recordings/dkc_clean_full_game_m8_tape.npz)
  - Endpoint screenshot (Real Staff Credits): [`recordings/dkc_clean_full_game_m8_end.png`](../recordings/dkc_clean_full_game_m8_end.png)
- **All 6 Worlds + Gang-Plank Galleon cleared continuously from cold power-on (Clean Any% No Major Glitches — built-in Warp Barrels allowed, v1.0 overworld Map Warp glitch excluded):**
  - Boot (`00_boot_to_w1_1`, 1,952f): Cold power-on → File 1 → World 1-1 Jungle Hijinxs
  - **World 1 — Kongo Jungle (100%):** Jungle Hijinxs (`0x16`), Ropey Rampage (`0x0C`), Reptile Rumble (`0x01`), Coral Capers (`0xBF`), Barrel Cannon Canyon (`0x17`), **Boss Very Gnawty** (`0xE0`)
  - **World 2 — Monkey Mines (100%):** Winky's Walkway (`0xD9`), Mine Cart Carnage (`0x2E`, built-in warp `0xCC`), Bouncy Bonanza (`0x07`), Stop & Go Station (`0x31`, built-in warp `0xCD`), Millstone Mayhem (`0x42`), **Boss Master Necky** (`0xE1`)
  - **World 3 — Vine Valley (100%):** Vulture Culture (`0xA5`), Tree Top Town (`0xA4`, built-in warp `0x54`), Forest Frenzy (`0xD0`), Temple Tempest (`0x43`), Orang-utan Gang (`0x0D`), Clam City (`0xDE`), **Boss Queen B.** (`0xE5`)
  - **World 4 — Gorilla Glacier (100%):** Snow Barrel Blast (`0x24`), Slipslide Ride (`0x6D`, built-in DK ceiling warp `0x62`), Ice Age Alley (`0xA7`), Croctopus Chase (`0x3E`), Torchlight Trouble (`0x14`), Rope Bridge Rumble (`0xCE`), **Boss Really Gnawty** (`0xE2`)
  - **World 5 — Kremkroc Industries, Inc. (100%):** Oil Drum Alley (`0x40`), Trick Track Trek (`0x2F`, built-in roll-jump warp `0xBD`), Elevator Antics (`0x18`), Poison Pond (`0x22`), Mine Cart Madness (`0x27`), Blackout Basement (`0x41`), **Boss Dumb Drum** (`0xE3`, 5 minion waves)
  - **World 6 — Chimp Caverns (100%):** Tanked Up Trouble (`0x30`, `0x116D+2*slot` fuel instrumentation), Manic Mincers (`0x12`), Misty Mine (`0x0A`), Loopy Lights (`0x36`), Platform Perils (`0x2B`), **Boss Master Necky Snr.** (`0xE4`)
  - **Gang-Plank Galleon — Final Boss (100%):** **King K. Rool** (`0x68`, 0-damage clear across Phases 1–2 → Fake Kredits `act=175` → Phase 3 wake-up `act=176` → final blow `act=178` → Cranky's ending cutscene `0x16` → Restored Banana Hoard `0x4C` → Full Cast Roll & Real Staff Credits `0x5E`)
- **Token-First Toolkit & Architecture:**
  - Research dossier: [`docs/dossier.md`](dossier.md)
  - Verified WRAM map: [`docs/ram_map.md`](ram_map.md)
  - Reusable Token-First solver & boss FSMs: [`token_solver.py`](../token_solver.py), [`boss_fsms.py`](../boss_fsms.py), [`route_builder.py`](../route_builder.py)
  - `retro_harness.fastcore` parity: 0 WRAM diffs vs stock `stable-retro` across all 188,105 frames (41 chained segments).

## Not yet verified

- Optional speedrun polish (`polish_tape`) or 101% All-Bonus-Rooms category.

## Blocker

None (M8 verified).
