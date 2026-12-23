# ALTTP randomizer tooling

Commands and traps: `AGENTS.md`. Verified results: `docs/STATUS.md`.

## Base ROM

Japanese 1.0 only (same dump family as SMZ3).

| Dump | Path | xxHash32 (seed `SMZ3`) | SHA-1 | Package |
|------|------|------------------------|-------|---------|
| JP 1.0 | `roms/zelda3_jp.sfc` | `0x8AC8FD15` | `e7e852f0159ce612e3911164878a9b08b3cb9060` | `alttp_rando`, `smz3` |
| USA | `roms/zelda3.sfc` | different | `6d4f10a8b10e10dbe624cb23cf03b88bb8252973` | `alttp/` only |

Internal LoROM title must be `ZELDANODENSETSU`, not `THE LEGEND OF ZELDA`.
`scripts/setup_rom.py` wires relative symlinks and refuses the USA dump.

## Seed Generator & Patching Pipeline

ALTTPR seeds are fetched from `https://alttpr.com` via `pyz3r` +
`python-bps-continued` (`uv sync --extra smz3`) and patched onto `roms/zelda3_jp.sfc`
into 2 MiB English ALTTPR v31 ROMs (32 KiB cart SRAM, `0x7FD8=0x05`):

```bash
uv run python -m alttp_rando.scripts.fetch_seeds --count 5 --preset open
uv run python -m alttp_rando.scripts.fetch_seeds --repatch   # 100% offline rebuild
```

## Corpus Layout (`roms/alttp_rando/`, gitignored)

```text
roms/alttp_rando/
├── manifest.json                         # SeedEntry index (idx, hash, mode, rom_path, rom_sha256, ...)
├── base/<md5>.bps                        # Cached ALTTPR base BPS patch for offline --repatch
└── seed_<N>/
    ├── alttpr_<mode>_seed<N>.sfc         # 2 MiB patched LoROM
    ├── spoiler.json                      # Official ALTTPR spoiler (216 locations, spheres, prizes, medallions)
    ├── seed_data.json                    # Hash, settings, patch dict (offline reproducible rebuild)
    ├── boot_tape.npy                     # Clean 654f power-on -> Link's House input tape
    └── boot_first_play.state             # Optional dev shortcut (never used for power-on verification)
```

Legacy fixture packages under `snes/alttp_rando/seeds/` (`demo_seed`,
`fixture_1337..1339`) remain JP vanilla metadata fixtures for offline unit tests.
