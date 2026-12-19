---
name: game-dossier
description: "Compile a 0-CPU upfront research dossier (<console>/<game>/docs/dossier.md) from primary sources (Data Crystal, TASVideos GameResources, RHDN, SMWCentral/DKC Atlas, 6502/65816 disassemblies, speedrun.com Any% routes) before starting any new NES/SNES game, entering a new chapter or world, or debugging a stalled segment."
---

# Game Dossier (0-CPU Upfront Research)

Spend tokens reading primary sources **before** burning emulator CPU. A solid
dossier eliminates hours of blind RAM hunting, wrong route assumptions, and
brute-force search over mechanics that are already documented.

Output path: `<console>/<game>/docs/dossier.md`.

## When to run

- Before writing `ram.py`, boot scripts, or policies for a new NES or SNES game.
- Before entering a new world, chapter, dungeon, or boss rush in an active game.
- Before attempting to fix a stalled segment whose underlying mechanics, hitboxes,
  or invulnerability rules are still guessed rather than known.

## Parallel fan-out (0% CPU)

Dossier building touches zero emulators and needs no ROM boot. When onboarding a
batch of titles or preparing multiple worlds, launch **5–10 research subagents
in parallel** (one game per subagent) to produce `<console>/<game>/docs/dossier.md`
concurrently at 0% CPU.

## Approved primary sources

External route references, RAM maps, and disassemblies are approved development
accelerators (`docs/FULL_RUN_PROCESS.md`) and do **not** make a Clean attempt
assisted. Prioritize high-trust primary sources in this order:

1. **RAM maps & technical wikis:** Data Crystal (`datacrystal.tcrf.net`),
   TASVideos GameResources (`tasvideos.org/GameResources`), ROMhacking.net
   (RHDN) documents, SMWCentral, DKC Atlas, StrategyWiki / game-specific technical
   wikis.
2. **Disassemblies & decompilations:** Open-source 6502 (NES) and 65816 (SNES)
   disassemblies, symbol files (`.sym`, `.mlb`, `.nl`), and Lua HUD scripts from
   TASVideos submissions.
3. **Speedrun & TAS routes:** `speedrun.com` Any% guides and leaderboards,
   TASVideos submission notes (specifically built-in warps, passwords/codes,
   option-menu settings, stage skips, boss quick-kills, and safe strats).

Always link the exact source URL next to each claimed fact. Never invent
addresses or treat an unverified wiki claim as ground truth.

## Required structure of `<console>/<game>/docs/dossier.md`

Every dossier must include all five sections below, kept concise and directly
actionable for policy coding.

### 1. Target contract & shortest Clean Any% route

- Exact ROM region/revision target and menu/difficulty settings (e.g., 1P, Normal
  or shortest official Clear mode).
- Exact completion predicate: ending trigger, credits phase, final stage/room
  flag, and settle window.
- Shortest **Clean** Any% route (zero RAM writes, zero save-state loads during
  playback), explicitly noting:
  - Built-in warps, warp zones, stage selects, or option-menu shortcuts legal
    under the game's contract.
  - Required item/upgrade order vs. skippable detours.
  - Stage/room progression list with expected split count and rough duration.

### 2. Sourced & verified RAM map

Use a structured table and **tag every row** with `[sourced]` (from external
docs, not yet checked in our emulator) or `[emulator-verified]` (confirmed in a
trace on our exact ROM). Once verified, mirror stable addresses into
`docs/ram_map.md` and `ram.py`.

Required categories (mark explicitly as `unknown — verify in trace` if absent
from public sources):

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x....` | `u8` / `s16` / `u16` | Player X/Y, subpixels, VX/VY, grounded/state, facing, HP, lives, iframes | `[sourced]` | URL or trace |
| `0x....` | … | Camera / scroll X/Y, screen/room/stage/area ID, game mode | `[sourced]` | URL or trace |
| `0x....` | … | Entity/object table: base address, slot count, stride, type ID, X/Y, HP, signedness, invuln/state byte | `[sourced]` | URL or trace |
| `0x....` | … | Clear/transition/boss-defeated/ending/credits flags | `[sourced]` | URL or trace |
| `0x....` | … | RNG / frame counter byte(s) | `[sourced]` | URL or trace |
| `0x....` | … | WRAM collision / metatile / tilemap buffer pointer & dimensions (for `retro_harness.tilemap`) | `[sourced]` | URL or trace |

### 3. Boss state machines & safe strats

For every mandatory boss (and recurring miniboss):

- Boss HP address (and signedness/underflow quirk, e.g., `0xFF` = dead vs `0x00`),
  active/phase byte, and invulnerability timer/flag.
- Attack phases, telegraph cues (RAM state or position), hitbox/hurtbox
  windows, and projectile entity IDs.
- Known safe positions, bait loops, or quick-kill patterns suitable for a
  50–100 line reactive policy.

### 4. Known control & emulator quirks

Call out hardware/game traps before writing the first input loop:

- **Rising-edge vs. level-triggered buttons:** attacks, jumps, or menus that
  require a 1-frame release before re-triggering.
- **Opposing D-pad (`L+R`, `U+D`):** whether the game glitches/exploits it or
  whether the target core masks it (`snes9x` vs `libretro` cores).
- **Lag frames / polling cadence:** frames where controller input is ignored
  (scrolling transitions, boss intros, sprite overload).
- **Audio/DSP & core parity (SNES):** whether `skip_dsp=True` (`SnesFastFactory`)
  diverges from the reference evaluation core (`stable-retro`). `NesFastFactory`
  is checked against it frame by frame and needs no such question.

### 5. Open questions for a single `<10s` verification trace

List the exact unknowns to settle in **one short scripted trace** (never blind
probing):

- Which `[sourced]` addresses shift on our ROM revision (e.g., US vs JP offset).
- Exact byte values at boot, first controllable frame, stage clear, death, and
  ending/credits.
- Exact WRAM tilemap/collision stride and solid-tile mask (if extracting a guide
  path with `retro_harness.tilemap.extract_guide_from_grid`).

## Handoff

Once `<console>/<game>/docs/dossier.md` is written, switch to the
`token-first-solve` skill: verify the open questions in a single `<10s` trace,
flip confirmed rows from `[sourced]` to `[emulator-verified]`, and build the
reactive policy before touching any search loop.
