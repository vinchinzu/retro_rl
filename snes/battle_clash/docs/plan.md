# Plan — Battle Clash

Ladder #9 (tier 2). **Clean M8 complete and verified** (2026-12-20).

## Control style

Super Scope aiming via `SuperScopeEnv` (Port 1, libretro device `260`, 1:1
relative pixel deltas clamped to `[0..255, 0..223]`, `trigger`/`cursor`/`turbo`/`pause`).

## Verified RAM

See [`ram_map.md`](ram_map.md):
- OAM shadow table: `$01D0..$03CF` (128 sprites × 4B; Anubis projectiles use `palette == 2`)
- Shot timer: `$1330` (u8, `0..26`)
- Energy Bolt charge: `$14B8` (u8, `0..96`)
- Enemy HP: `$15A0` (u8, `0..128`, wraps `>128` on overkill)
- Destructible boss sub-part HPs: `$15A4..$15B5` (`9 × s16 LE`)
- Player HP: `$15C0` (u8, `0..128`, wraps to `255` on KO)

## Achieved milestones

- **M1–M7 (Clean):** Single contiguous cold-power-on tape
  `recordings/clean_m7_tape.npz` (`108,479` frames, `loads=0`, `ram_writes=0`)
  clearing all 10/10 battles (including Ivan and Anubis Form 2 both `128/128`
  no-hit) into full ending credits. 2× cold replays on `snes9x_fast_libretro.so`
  match bit-identical WRAM SHA-256
  `62113db4e5f9539db372ce39deb78457e0e7e13ec2ad7b9a4e77a97b009b949c`.
- **M8 (Clean):** `recordings/clean_m8_full.mp4` (H.264 `512×448` + 32 kHz
  stereo AAC, `108,479/108,479` frames, `1805.01s`) recorded from cold power-on
  on stock `snes9x_libretro.so` matching the exact same WRAM SHA-256.
  Evidence: `recordings/clean_m8_video_evidence.json`.

## Future (optional)

- Regenerate `docs/GAME_MATRIX.md` from `docs/manifests/*.yaml`.
- Optional runtime/speedrun polish (e.g., extend credits tail past `Translator`
  to final screen if desired, or chase higher-HP clears on Valius/Baron/Thanatos P1).
