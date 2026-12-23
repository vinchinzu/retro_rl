# Status — Joe & Mac


## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on full-game clear, Stages 1–12 → Blue Devil defeat (`f=121408`) → full credits & `THE END` (`64` segs, `126,808f` / `2,113.47s`, `mode=28`, exact `131,072/131,072` WRAM parity `fastcore` ↔ 2x `stable-retro`, WRAM SHA-256 `ce93c933391b9049…`, MP4 `336.9 MB`) |
| Last verification | 2026-12-20 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M8 verified** (Clean cold power-on full run + MP4 + 2x deterministic replay + visual ending check) |
| Integration | `JoeAndMac-Snes` |
| ROM zip | `Joe & Mac - Caveman Ninjas.zip` |

## Done

- Directory layout, integration stubs, `scripts/setup_rom.py`, and focused unit tests (`4 passed`)
- Fixed 3 bugs in [verify_and_record.py](../verify_and_record.py) (`use_restricted_actions=retro.Actions.ALL`, capturing `46_blue_devil` reference WRAM before cold replay, removing stale duplicate `06_s2_boss_p2`)
- Resolved the `!FSRAW02` 1-frame seam desync at `10_s3_boss` → `11_s3_clear_to_ow` cleanly in **zero extra frames** (exact `802f`): replaced `11_s3_clear_to_ow` with `Lx28, STx4, nopx9, STx4, nopx757` (saving full `#!s9xsnp:0009` `end.state`), aligning `(0x28, 0x89, 0x8e, 0x8f) = (165, 27, 84, 16)` on the overworld. That restored `diffs=0` (`131,072/131,072` WRAM bytes) by `14b_s4_boss`, `18_s5_boss`, `18c_s5_boss_p3`, `22_s6_boss`, `26_s7_boss`, `30_s8_boss`, and kept Seam 2 (`30_s8_boss` → `31_s8_clear_to_ow` → `34_s9_boss` → `46_blue_devil` → `47_ending_credits`) bit-exact with no changes needed
- Verified full Clean **M8** cold power-on run (`retro.State.NONE`, `0` state loads, `0` RAM writes) via `python -m joe_and_mac.verify_and_record`:
  - **64 segments**, **126,808 frames** (`2,113.47s`), Blue Devil defeated at `f=121,408` (`mode=12`, `hp=2`, `lives=0`), ending `mode=28` (`hp=1`, `lives=0`)
  - **Bit-exact 131,072/131,072 WRAM parity** `fastcore` ↔ `stable-retro` Pass 1 (`ce93c933391b9049372e10cee7acf19948c2040e22b2b54d4e2e09ee63c7a214`)
  - **2x independent cold power-on `stable-retro` determinism passes** matching WRAM SHA-256 identically
  - Artifacts:
    - [joe_and_mac_clean_m8.mp4](../recordings/joe_and_mac_clean_m8.mp4) (`336,912,825` B)
    - [joe_and_mac_clean_m8.npz](../recordings/joe_and_mac_clean_m8.npz) (`tape_sha256=a94594ddb5715deaf74d149b97cfab6fb97c077c1215a0ede76609d6eb925d31`)
    - [joe_and_mac_clean_m8.json](../recordings/joe_and_mac_clean_m8.json)
  - Visually inspected 4 verification PNGs under `recordings/`:
    - `m8_final_boss_clear.png` (`f=122008`: `"GREAT! YOU'VE DONE IT."`, score `72800`, rescued cavewoman)
    - `m8_credits.png` (`f=122408`: `"PRODUCER YOSHI NAKAMURA"`)
    - `m8_cavewomen_credits.png` (`f=125408`: cavewomen credits roll)
    - `m8_the_end.png` (`f=126408`: `"THE END"`)

## Blockers / Not done

- None blocking M8. (Follow-up hygiene: `jm_beam_search` in [route_builder.py](../route_builder.py) still returns raw `!FSRAW02` `StateSlots` bytes for future rebuilds; saving `env.em.get_state()` avoids the round-trip mismatch in new segment searches.)

## Next

Regenerate `docs/GAME_MATRIX.md` when ready (`uv run python docs/generate_game_matrix.py`), and optionally update `jm_beam_search` in [route_builder.py](../route_builder.py) to emit full `#!s9xsnp:0009` states for any future route rebuilds.
