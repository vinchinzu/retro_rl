# Autoplay and speedrun plan

## Verified baseline (2026-12-13)

A full **Clean cold power-on (`retro.State.NONE`) 11-exit Star Road Any% completion**
is verified end-to-end in `stable-retro` with 0 state loads, 0 RAM writes, and 0
deaths (`min_lives=4`), reaching Bowser defeat, Princess Peach rescue, full
credits, and the "THE END" screen (`GameMode 0x27 -> 0x29`) in 72,216 frames
(20m 03.6s @ 60fps). See [STATUS.md](STATUS.md).

Local USA ROM: `snes/SMW/roms/smw.sfc` /
`snes/SMW/custom_integrations/SuperMarioWorld-Snes-v0/rom.sfc` (SHA1
`6b47bb75d16514b6a476aa0c73a683a2a4c18765`).

Re-verify and render from cached build checkpoints:

```bash
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python -m SMW.verify_and_render
```

## Phase 1: autoplay foundation (complete)

- [x] Create `SMW/` workspace.
- [x] Add custom stable-retro integration metadata and expanded RAM fields.
- [x] Register initial stable-retro level states in `retro_harness.platformer`.
- [x] Install the local ROM and verify SHA1.
- [x] Verify bit-exact WRAM parity between `retro_harness.fastcore` (`skip_dsp=True`) and `stable-retro` cold power-on.

## Phase 2 & 3: chained 11-exit route (complete)

Built via `snes/SMW/route_builder.py`, `build_yi.py`, `build_dp.py`,
`build_ds.py`, `build_dsh.py`, `build_star.py`, `build_bowser.py`, and
`build_bowser_fight.py` (no ACE/credits-warp glitches):

- [x] Cold boot -> Yoshi's Island 2 (`0x2A`) -> Yoshi's Island 3 (`0x27`) -> Yoshi's Island 4 (`0x26`) -> #1 Iggy's Castle (`0x25`)
- [x] Donut Plains 1 secret keyhole (`0x15`, Cape flight) -> Donut Secret 1 secret keyhole (`0x0A`) -> Donut Secret House secret exit (`0x13`, Big Boo Boss -> Star Road 1)
- [x] Star World 1 (`0x58`), Star World 2 (`0x54`), Star World 3 (`0x56`), Star World 4 (`0x59`) — all 4 secret keyholes with Cape retained
- [x] Bowser's Castle Front Door (`0x31`, Door 2 -> Door 8 -> Bowser Hallway -> 3-phase Bowser fight) -> Princess Peach rescue -> full credits -> "THE END"
- [x] Two independent cold power-on `stable-retro` passes confirming bit-exact final WRAM SHA-256 (`c38baee8724d5b3d...`) and rendered MP4 + JSON manifest + NPZ tape under `snes/SMW/recordings/`.

## Phase 4: speedrun tightening (future)

- [ ] Frame-shave per-segment beam parameters (finer chunk sizes, faster overworld walks, skip Cape detour where unnecessary or use faster Cape fly-overs).
- [ ] Keep Cape Mario through Bowser's Castle Door 2 / Door 8 / Hallway for a faster Bowser fight.
- [ ] Add automated segment timing comparison reports and regression benchmarks.
- [ ] Explore longer categories (e.g., 96-exit or All Castles) on top of the same `fastcore` + Map16/SpriteDataPtr toolkit.
