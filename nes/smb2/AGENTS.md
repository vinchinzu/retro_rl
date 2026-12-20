# Agent Instructions — smb2

```bash
# Unit tests (no ROM required)
RETRO_MAX_JOBS=2 uv run pytest nes/smb2 -q

# Stitch checkpoints, replay from cold power-on, capture ending screenshot, emit M7 manifest
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \
    uv run python nes/smb2/scripts/solve_game.py

# Dual-core bit-exact parity check (stable-retro vs fceumm_fast_libretro.so)
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \
    uv run python -m retro_harness.fastcore.nes replay --jobs 2 \
    nes/smb2/recordings/smb2_full_clean_power_on.npz
```

- `nes/smb2/ram.py`: Verified WRAM + cart SRAM (`$6000`) tilemap + 9-slot entity + ending predicates (`GameMilestoneCounter` `$06F3`, `BossBeaten` `$04B8`, `MusicPlaying2` `$0606`).
- `nes/smb2/solver.py`: `NesFastFactory` + `beam_search` + hardware `dedup_addrs` solver (area navigation, Subspace warps, Rockets, Albatoss/Pidgit riding, Mushroom Block / Egg / Vegetable boss fights).
- `nes/smb2/scripts/solve_game.py`: Reproduces `nes/smb2/recordings/smb2_full_clean_power_on.npz`, `smb2_full_clean_power_on.json`, and `ending_credits.png` strictly from cold power-on (`retro.State.NONE`, 0 RAM writes, 0 mid-run state loads).
- Never use `tas_oracle.py` / TASVideos #1724M inputs in production runs — the full M7 run is 100% synthesized by `nes/smb2/solver.py`.
