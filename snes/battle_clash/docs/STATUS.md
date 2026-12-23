# Status — Battle Clash


## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on clears all 10 battles (Ivan & Anubis Form 2 both `128/128` no-hit) through full staff-roll credits (`108,479` frames); 2× `snes9x_fast_libretro.so` + stock `snes9x_libretro.so` bit-identical WRAM SHA-256; H.264+AAC MP4 verified |
| Last verification | 2026-12-20 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **complete — Clean M8 verified** |
| Integration | `BattleClash-Snes` |
| ROM zip | `Battle Clash.zip` |

## Done

- Fixed broken symlink `custom_integrations/BattleClash-Snes/rom.sfc` -> `../../roms/Battle Clash.smc`
- Built `superscope_env.py`: direct standard libretro C API driver for
  `retro_harness/fastcore/snes9x_fast_libretro.so` and stock `snes9x_libretro.so`
  with Port 0 `SNES Joypad (device=1)` and Port 1 `SuperScope (device=260)`
  (exact 1:1 relative deltas clamped to `[0..255, 0..223]`,
  `trigger`/`cursor`/`turbo`/`pause`, WRAM, RGB565 frame capture, optional
  stereo int16 PCM audio capture, save/load states) — zero edits to shared core
- Verified Super Scope passes `SHOOT SCREEN !`, `ADJUST AIM` (bull's-eye `(118, 106)`),
  `TEST AIM` (`cursor`), `SELECT GAME` (`1 PLAYER GAME` / `BATTLE GAME`), and `LET'S BATTLE`
- Mapped & verified WRAM addresses in `ram.py` and [`ram_map.md`](ram_map.md):
  OAM shadow `$01D0..$03CF` (Anubis projectiles use `palette == 2`),
  shot timer `$1330`, Energy Bolt charge `$14B8` (`0..96`),
  enemy HP `$15A0` (`0..128`), destructible boss sub-part HP table
  `$15A4..$15B5` (`9 × s16 LE`), player HP `$15C0` (`0..128`)
- Built reactive campaign solver `solve_campaign.py` and natural-entry chainer `chain_m7.py`
  using OAM core clustering, pixel-level pink interception (Stages 1–9), and
  double `iBi` bomb + OAM `palette == 2` cell-grouped pulse interception +
  shoulder-first Energy Bolt targeting (Stage 10 Anubis Form 2)
- Verified continuous cold power-on (`0` loads, `0` RAM writes) clearing all 10/10 battles
  into full ending credits (`recordings/clean_m7_tape.npz`, `recordings/clean_m7_manifest.json`):
  - KO #1 **Garam (New York)**: frame `5,488`, `114/128 HP`
  - KO #2 **Scarab (Cairo)**: frame `13,936`, `111/128 HP`
  - KO #3 **Lorca (London)**: frame `21,170`, `113/128 HP`
  - KO #4 **Artemis (Andes)**: frame `26,300`, `77/128 HP`
  - KO #5 **Schneider (Kyoto)**: frame `31,832`, `108/128 HP`
  - KO #6 **Ivan (Oceania)**: frame `52,754`, **`128/128 HP` (no-hit)**
  - KO #7 **Valius (Babel)**: frame `61,796`, `33/128 HP`
  - KO #8 **Baron (Moonbase Luna)**: frame `71,899`, `14/128 HP`
  - KO #9 **Thanatos Form 1**: frame `80,140`, `7/128 HP`
  - KO #10 **Thanatos Form 2 (Anubis)**: frame `90,479`, **`128/128 HP` (no-hit)**
  - Full credits tail through frame `108,479` (`CLEAR TIME 00'39"48`, `CLEAR TIME 01'38"26`,
    `BATTLE CLASH`, `Directors`, `Title Design Director`, `Sound Programming & Effects`,
    `Translator` — visually inspected in `recordings/m7_frames/verify_*.png`)
- Verified **M7 determinism** across 2× independent cold power-on replays on
  `snes9x_fast_libretro.so` (`loads=0`, `ram_writes=0`, `108,479` frames):
  `wram_sha256 = 62113db4e5f9539db372ce39deb78457e0e7e13ec2ad7b9a4e77a97b009b949c`
- Verified **M8 video & audio** (`scripts/record_m8_video.py` ->
  `recordings/clean_m8_full.mp4`, `recordings/clean_m8_video_evidence.json`):
  - Stock `snes9x_libretro.so` cold replay matched the exact same WRAM SHA-256 (`62113db4...`)
  - H.264 `512×448` @ `318704/5303` fps, `108,479/108,479` frames (`frame_count_matches=true`),
    duration `1805.01s`, AAC `32000 Hz` 2-channel stereo (`has_audio=true`)
  - MP4 SHA-256: `69945a98c761421302d3ab4d3944c4100ea1f799a43ea231bc1b21272a1674b1`
- Added unit/smoke tests in `tests/test_battle_clash.py` (including `read_boss_parts`)

## Not done

- Optional: regenerate repo-wide `docs/GAME_MATRIX.md` from `docs/manifests/*.yaml`
  in a top-level docs update pass.

## Next

Done (Clean M8 verified). Optional future work: Silver/Gold runtime polish or
speedrun/no-hit optimization across earlier stages.
