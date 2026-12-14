# Plan: Donkey Kong Country

Facts: [STATUS.md](STATUS.md). WRAM map: [ram_map.md](ram_map.md). Research dossier: [dossier.md](dossier.md). Commands: [../AGENTS.md](../AGENTS.md).

## Current State: M8 Verified (Complete)

All 41 cold power-on segments (`00_boot_to_w1_1` through `40_w7_boss_king_k_rool` → Real Staff Credits `0x5E`) are persisted under `snes/donkey_kong_country/logs/route_build/` and verified **2× bit-exact** in stock `stable-retro` from `retro.State.NONE` (0 state loads, 0 RAM writes, 188,105 frames, 14 lives, both Kongs alive):

```bash
# Re-verify full 188,105-frame Clean cold power-on run with 2x bit-exact WRAM parity:
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 \
  uv run python snes/donkey_kong_country/verify_prefix.py --verify-2x

# Re-encode full M8 MP4 + manifest + tape + endpoint PNG:
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 \
  uv run python snes/donkey_kong_country/verify_prefix.py --record-mp4 --verify-2x
```

## Optional Future Work

- **Speed optimization:** Run `retro_harness.reference_follow.polish_tape` on non-warp stages and tighten boss cycles to push Any% time down.
- **101% category:** Optional bonus-room & K-O-N-G collection route.

## Engineering Notes & Traps

- **Stage-clear predicate:** `ram[0x0527] != 0 and ram[0x0579] != 2 and ram[0x0575] >= start_lives` (for overworld forks & post-warp rooms, `0x0040 == level_id` is still a valid clear).
- **Kong death actions:** DK single-Kong death is `ak == 1 and act == 0x10`; Diddy single-Kong death is `ak == 2 and act == 120` (must be pruned immediately in evaluators/BFS so dying Kongs don't score higher `cam_x` during the 30f death freeze).
- **Underwater & moving-platform 2D BFS cell math:** Always ensure per-chunk displacement exceeds `(cell_x, cell_y)` (`chunk=32, cell_x=18, cell_y=18` underwater; `chunk=12, cell_x=14, cell_y=14` on slow moving arrow platforms).
- **Tanked Up Trouble fuel gauge:** Per-platform 5-bar fuel counter is at `ram[0x116D + 2 * plat_slot]` (for `type == 88` platforms).
- **King K. Rool (`0x68`):** `slot 6` (`type=112`); bare-head vulnerable flag is `ram[0x1AF1] == 2`; hurt flash is `ram[0x10DD] == 168`; Fake Kredits collapse is `act == 175` (wakes up at `+1,799f` with `act == 176`); final Phase 3 defeat is `act == 178`.
- **Fastcore pool cap:** Keep `jobs <= 8` (32-core host) and export `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1`.
