# fastcore: search cores for rollout workers

Two emulator builds that run the same emulation as stable-retro's cores and
leave out what a search does not read. A state saved on one loads on the other,
and a tape found here plays back on stable-retro unchanged.

| | SNES | NES |
|---|---|---|
| Built from | the wheel's snes9x | the wheel's fceumm |
| Build | `build.sh` | `build_nes.sh` |
| Use | `search.SnesFastFactory(rom)` | `search.NesFastFactory(GAME, game_dir=GAME_DIR)` |
| Check | `python -m retro_harness.fastcore verify --rom ROM STATE...` | `python -m retro_harness.fastcore.nes verify` |

The `.so` files are not in git. Build them once per machine, and again after the
patch changes.

## NES

```bash
retro_harness/fastcore/build_nes.sh                                  # 2 s
retro_harness/fastcore/build_nes.sh --pgo nes/*/roms/*.nes           # 30 s, about 20% faster
uv run python -m retro_harness.fastcore.nes verify                   # after every build
uv run python -m retro_harness.fastcore.nes bench
uv run python -m retro_harness.fastcore.nes replay [TAPE.npz ...]    # published tapes, both cores
```

Without a build, `NesFastFactory` loads the wheel's own fceumm through the same
host: same results, slower. `FASTCORE=0` forces that.

What `fceumm_fast.patch` changes while video and audio are off:

- Pixels are drawn only on lines where sprite-0 hit is still pending; lines with
  no pending hit advance the scroll address directly with zero VRAM fetches.
- Sprite overflow comes from a per-scanline count; only sprite 0 is fetched.
- No audio is synthesised. The APU's counters, IRQs and DMC fetches still run.
- The CPU loop keeps registers in locals and calls the APU only when one of its
  events is due.
- A wait loop that changes nothing is recorded once and then advanced by table,
  up to the next interrupt, APU event or frame.
- `fn_save_fast` / `fn_restore_fast` (`!FNRAW01`) flatten all `SFORMAT` tables
  once per ROM into a contiguous L1-cache `memcpy` span list (~0.7 µs save,
  ~1.1 µs load, zero heap allocations); `beam_search` uses raw snapshots in
  `StateSlots` and converts only the winning `final_state` back to canonical
  `FCS` bytes for `stable-retro`.

`verify` compares the whole save state after every frame. Only `NREG`, the noise
channel's shift register, may differ: nothing but audio synthesis reads it.

Speed over stable-retro is 3x to 7x by game. Punch-Out gets 2x, because its
mapper watches every tile fetch. Contra and TMNT I-III spin on a random-number
loop instead of waiting, so there is nothing to skip.

Extra exports, through `ctypes`: `fn_polls()` counts controller reads, so a
frame that adds none is a lag frame. `fn_peek(addr)` reads RAM or code without
side effects. `fn_set_fceux(1)`, before the ROM loads, switches to FCEUX's
power-on RAM and OAM DMA length so its movies sync. That is not stable-retro's
timing: a tape made that way is a reference, not a result.

### Power-on

`make_nes_env(rom).reset()` gives the same state as stable-retro's
`State.NONE` reset. Battery RAM starts zeroed, as on a new cartridge, here and in
`retro_harness.env.make_env`. fceumm itself leaves what `malloc` returned, so
Kirby's Adventure and Zelda II used to boot differently in every process.

stable-retro's `env.reset()` without a state does not power-cycle: call it once
on a new env, not between attempts.

## Search speed

- Leave `jobs` at 0 (all but 4 cores). Set `RETRO_MAX_JOBS` when several
  searches share the machine. Results do not depend on the count.
- Keep one job count per process: the pool is kept between searches and
  respawns (1.5 to 2 s) when the count or the ROM changes.
- Play whole chunks with `env.em.run_masks(masks, frames)`. Stepping per frame in
  Python costs more than the emulation.
- Pass `dedup_addrs=(...)` (gameplay-relevant RAM offsets) or `dedup=True` to
  `beam_search` / `policy_beam_search` for two-tier lock-free deduplication
  (C-level 64-bit RAM hashing + `/dev/shm` `VisitedTable`) that skips saving and
  transmitting revisited states before cloning.
- One process holds one open env per core. A second one restarts the first.
