# Agent instructions: alttp_rando

Single-game ALTTP randomizer modeled on `super_metroid/maprando/`. Reuse
`snes/alttp` primitives/controllers cleanly — never fork room policies and
never import legacy RAM-poking `alttp/dungeon/bosses/`.
Docs: `docs/STATUS.md`, `docs/plan.md`, `docs/RANDOMIZER.md`.

## ROM trap

Japanese 1.0 only: `roms/zelda3_jp.sfc` (xxh32 `0x8AC8FD15`, SHA-1
`e7e852f0159ce612e3911164878a9b08b3cb9060`, internal title `ZELDANODENSETSU`).
USA `roms/zelda3.sfc` belongs to `alttp/` only. Do not symlink it here.

## Commands

```bash
# 1) Wire JP 1.0 ROM & fetch/repatch real Open-mode ALTTPR seeds
uv run python -m alttp_rando.scripts.setup_rom
uv sync --extra smz3
uv run python -m alttp_rando.scripts.fetch_seeds --count 5 --preset open
uv run python -m alttp_rando.scripts.fetch_seeds --repatch

# 2) Interactive play (by corpus seed index/hash, direct ROM, or vanilla)
./play --seed 1
uv run python -m alttp_rando.scripts.play --rom roms/alttp_rando/seed_1/alttpr_open_seed1.sfc
uv run python -m alttp_rando.scripts.play --vanilla

# 3) Single-seed runner (blind or spoiler-guided, live guard, power-on tape)
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy PYGLET_HEADLESS=1 \
  uv run python -m alttp_rando --rom roms/alttp_rando/seed_1/alttpr_open_seed1.sfc \
  --steps 12 --live --record /tmp/seed1.npz [--spoiler roms/alttp_rando/seed_1/spoiler.json]

# Replay / headed / fork / repro / edge-ban / damage pooling
uv run python -m alttp_rando --rom <seed.sfc> --replay <tape.npz> [--headed] [--repro-step -1]
uv run python -m alttp_rando --rom <seed.sfc> --resume <tape.npz> --steps 20 [--fork-step N] [--ban-edge A:B] [--stats-from <path>]

# 4) Independent power-on verification (InputOnly: 0 loads, 0 writes, 0 opposing D-pad)
uv run python -m alttp_rando.verify_poweron roms/alttp_rando/seed_1/alttpr_open_seed1.sfc /tmp/seed1.npz [--require-clear]

# 5) Resource / damage / passed-check trajectory audit
uv run python -m alttp_rando.audit /tmp/seed1.npz --spoiler roms/alttp_rando/seed_1/spoiler.json

# 6) Multi-seed isolated-subprocess benchmark + baseline diff
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy PYGLET_HEADLESS=1 \
  uv run python -m alttp_rando.bench --seeds 1-5 --steps 12 --parallel 5 --live --verify-poweron \
  --out /tmp/bench.json [--spoiler-dir roms/alttp_rando] [--compare <baseline.json>]

# 7) Tests
QT_QPA_PLATFORM=offscreen uv run pytest snes/alttp_rando/tests -q
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy PYGLET_HEADLESS=1 uv run pytest snes/alttp_rando/tests -m rom -q
```

## Layout

| Path | Role |
|------|------|
| `env.py`, `boot.py`, `seed.py`, `scripts/fetch_seeds.py` | Per-seed `fastcore`/`retro` loader, clean power-on boot, manifest & `alttpr.com` patcher |
| `state.py`, `data/{regions,locations}.json`, `logic.py` | Read-only ALTTPR v31 WRAM/SRAM inventory + 113-check bit map + No-Glitches logic |
| `world.py`, `spoiler_guide.py` | Blind world graph + `ExecutionStats` damage model + spoiler sphere planner |
| `reactive_nav.py`, `skills.py`, `combat_adapter.py` | Clean `snes/alttp` reuse layer (24 live LW checks, OW/indoor A*, variable-loadout combat) |
| `tape.py`, `live.py`, `runner.py`, `__main__.py` | `.npz` tape banking, `LiveGuardEnv`, exploration loop, unified CLI |
| `verify_poweron.py`, `audit.py`, `bench.py` | `InputOnly` power-on auditor, resource/damage audit, multi-seed subprocess benchmark |
| `roms/alttp_rando/` (repo root, gitignored) | Real 5-seed Open-mode corpus (`manifest.json`, `base/*.bps`, `seed_1..seed_5/`) |

## Traps

- **32 KiB SRAM `get_ram()` layout:** Patched 2 MiB ALTTPR v31 ROMs expand cart SRAM to 32 KiB (`0x7FD8=0x05`), so `stable-retro` `env.get_ram()` is `0x2A000` (172,032 B) instead of `0x24000` (147,456 B). Always read WRAM via `alttp_rando.env.read_wram(env)` or slice the tail `raw[-0x20000:]` — never hardcode `WRAM_IDX = 0x4000`.
- **JP 1.0 / ALTTPR ROM table offsets:** `map8` attr table is `0x07FD94` (US is `0x071459`), `chest` table is `0x00E96C` (US is `0x00E96E`), `map16` is `0x078000` in both. Use `reactive_nav.{ow_tables_for_rom,chest_table_for_rom}`.
- **Swordless sentinel:** `$7EF359` holds `0xFF` temporarily when swordless/at smithy; treat `0xFF` as `0`.
- **Boss hygiene:** Dispatch bosses strictly through Clean `alttp.routes.*` controllers via `combat_adapter.py`; never import `alttp/dungeon/bosses/`.
- **Clean verification:** Always prove runs via `verify_poweron.py` (`0L/0W/0D`). `FirstPlay.state` / `boot_first_play.state` are dev conveniences, not continuous power-on proof.
- **Legacy vanilla fixtures:** `seeds/{demo_seed,fixture_1337..1339}` and `house_to_uncle` remain vanilla JP fixtures only; real shuffled-seed results come from `roms/alttp_rando/manifest.json`.
