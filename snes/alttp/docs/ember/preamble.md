# ALTTP Ember

Run commands from the repository root. Read `snes/alttp/AGENTS.md`, `snes/alttp/docs/tasks/residual.md` and the card first. `docs/STATUS.md` is planner-owned. The 2026-10-25 residual describes the historical A9 proof. Check the tape exists before attempting to reproduce it. The 2026-10-30 pins are useful development evidence. Each loaded state is practice even if it was captured from a power-on run.

```bash
export QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
```

The named sitting permits one room controller, one natural predecessor replay, and at most two attempts or 15 minutes of game work. Cap any individual local ROM command at `timeout 90s` unless a card gives a lower limit. Spend the remaining card time on useful comparisons, reproducible steps and review notes. Keep all generated files under `$EMBER_OUTPUT` unless the card names a source path. Use `$EMBER_BASE` as a read-only reference for existing evidence. Leave all existing pins, tapes, recordings, and prior reports intact.

Record room, module/submodule, control, layer, x/y, HP, sword, lamp, follower, keys and the first adverse delta. An Eastern key claim needs its actual dungeon bit or key count delta. A Clean claim needs a verified real predecessor, a matching power-on tape, the endpoint goal, and zero replay desyncs, loads, restores, writes, refills and deaths. A failed premise is a valid result when its exact command and output are preserved.
