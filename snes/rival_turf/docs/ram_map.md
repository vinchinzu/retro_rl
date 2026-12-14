# WRAM Map — Rival Turf! (SNES, USA)

All offsets are relative to SNES WRAM (`$7E:0000`, `env.wram` in `fastcore` or
`env.data.memory.blocks[0x7E0000]` in `stable-retro`). Verified on ROM with
100% bit-exact parity between `stable-retro` and `fastcore`
(`skip_dsp=False`, `smp_idle_skip=True`).

## Global State & Progression

| Address | Type | Name | Notes |
|---------|------|------|-------|
| `0x00AA` | `u8` | `game_mode` | `0x09` = active stage gameplay; changes on stage map / clear / ending |
| `0x00AB` | `u8` | `run_state` | `0x01` = active gameplay, `0x04` = stage/area transition, `0x00` = 1-frame hitstop or menu |
| `0x0120` | `u8` | `stage_id` | 0-indexed stage (`0` = Stage 1 Alley, `1` = Stage 2 Stadium, `2` = Stage 3 Bus/Subway, `3` = Stage 4 Warehouse, `4` = Stage 5 Tower, `5` = Stage 6 Big Al) |
| `0x0136` | `u8` | `area_id` | Sub-area counter within current stage |
| `0x10EA` | `u16` | `camera_x` | BG1 horizontal scroll / camera X |
| `0x10F5` | `u8` | `continues` | Continues remaining (starts at `5`, decrements on Continue START) |
| `0x12F0` | `u8` | `angry_mode_opt` | Option Mode `ANGRY MODE` (`0x00` = OFF, `0xFF` = ON) |

## Fighter Entity Table (`0x0200`, stride `0xD0`)

Each fighter occupies `0xD0` bytes:

- **Slot 0 (`0x0200`)**: Player 1 (`"FLAK    "` / `"NELSON  "`)
- **Slot 1 (`0x02D0`)**: Player 2
- **Slot 2 (`0x03A0`)**: Enemy / Boss slot 0
- **Slot 3 (`0x0470`)**: Enemy / Boss slot 1
- **Slot 4 (`0x0540`)**: Enemy / Boss slot 2
- **Slot 5 (`0x0610`)**: Enemy / Boss slot 3

### Per-Entity Offsets

| Offset | Type | Field | Notes |
|--------|------|-------|-------|
| `+0x00` | `u8` | `active` | `1` when active, `0` when empty |
| `+0x01` | `u8` | `facing` | `0x80` = facing right, `0x00` = facing left |
| `+0x02` | `u16` | `x` | 16-bit world X coordinate (little-endian) |
| `+0x05` | `u8` | `y` | Ground Y lane coordinate (walkable ~`95..175`; airborne enemies can go lower) |
| `+0x06` | `s16` | `z` | Vertical jump / airborne offset |
| `+0x17` | `s16` | `hp` | **Signed 16-bit HP** (`<h`). Player max `63`; bosses exceed `127` (e.g. `GENIE` = `255`). Entity dies when `hp < 0` |
| `+0x19` | `s16` | `disp_hp` | Displayed HUD HP bar value |
| `+0x1B` | `s16` | `max_hp` | Max HP (`63` for Player 1) |
| `+0x3F` | `u8` | `lives` | Player spare lives (`4` -> `3` -> `2` -> `1` -> `0`; `0xFF` triggers Continue screen) |
| `+0x88` | `char[8]` | `name` | 8-byte ASCII fighter name (`"FLAK    "`, `"NELSON  "`, `"BULLET  "`, `"CASE    "`, `"SKINNY  "`, `"WARRIOR "`, `"BUTCH   "`, `"GENIE   "`, `"ARNOLD  "`, `"SLEDGE  "`, etc.) |

## Pickups / Items / Objects (`0x06E0`, stride `0x80`)

| Slot | Base | Notes |
|------|------|-------|
| 0 | `0x06E0` | `+0x00` active, `+0x02` `u16` X, `+0x05` `u8` Y |
| 1 | `0x0760` | Same layout |
| 2 | `0x07E0` | Same layout |
| 3 | `0x0860` | Same layout |

## Controls (Default Option Mode)

- **Move**: D-Pad (`UP`, `DOWN`, `LEFT`, `RIGHT`)
- **Run**: `L` or `R` shoulder + D-Pad (`L` + dir + `Y` performs running shoulder tackle/headbutt)
- **Normal Attack / Grapple / Pickup**: `Y`
- **Jump**: `B` (`B` + dir -> `Y` performs flying jump kick)
- **Special Attack**: `A`
