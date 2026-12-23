# EarthBound (USA v1.0) — WRAM Map

All offsets are relative to WRAM base `$7E0000` (read via
`bytes(env.data.memory.blocks[0x7E0000])`). Addresses were derived from
`ebsrc/src/bankconfig/common/ram.asm` + `include/structs.asm` (USA build, 30/30
sentinels verified) and verified against live `stable-retro` traces
(`boot_probe.py`, `opening_v4`).

| WRAM Offset | SNES Addr | Width | Meaning | Status | Access | Consumers |
|---|---|---|---|---|---|---|
| `0x0002` | `$7E0002` | `u8` | `FRAME_COUNTER` | `[emulator-verified]` | R | `ram.py` |
| `0x000D` | `$7E000D` | `u8` | `INIDISP_MIRROR` (`0x0F`=lit, `0x80`=blank) | `[emulator-verified]` | R | `ram.py` |
| `0x0020` | `$7E0020` | `u16` | `IRQ_CALLBACK` | `[sourced]` | R | `ram.py` (credits) |
| `0x0024` | `$7E0024` | `u16` | `RAND_A` | `[emulator-verified]` | R | `ram.py` |
| `0x0026` | `$7E0026` | `u16` | `RAND_B` | `[emulator-verified]` | R | `ram.py` |
| `0x003B` | `$7E003B` | `u16` | `BG3_Y_POS` (credits scroll) | `[sourced]` | R | `ram.py` (credits) |
| `0x00A7` | `$7E00A7` | `u32` | `TIMER` | `[sourced]` | R | `ram.py` |
| `0x0A62` | `$7E0A62` | `30×u16` | `ENTITY_SCRIPT_TABLE` (`0xFFFF`=unused) | `[emulator-verified]` | R | `ram.py` |
| `0x0B8E` | `$7E0B8E` | `30×u16` | `ENTITY_ABS_X_TABLE` (leader=slot 24) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x0BCA` | `$7E0BCA` | `30×u16` | `ENTITY_ABS_Y_TABLE` | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x2C9A` | `$7E2C9A` | `30×u16` | `ENTITY_NPC_IDS` | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x2CD6` | `$7E2CD6` | `30×u16` | `ENTITY_SPRITE_IDS` | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x2D12` | `$7E2D12` | `30×u16` | `ENTITY_ENEMY_IDS` | `[sourced]` | R | `ram.py` |
| `0x4372` | `$7E4372` | `u16` | `LOADED_MAP_TILESET` | `[emulator-verified]` | R | `ram.py` |
| `0x4380` | `$7E4380` | `u16` | `SCREEN_X_PIXELS` (`+2` Y) | `[emulator-verified]` | R | `ram.py` |
| `0x4A8C` | `$7E4A8C` | `u16` | `CURRENT_BATTLE_GROUP` (Coil Snake=`1`, Crow=`3`, Starman Jr.=`474`) | `[emulator-verified]` | R | `ram.py` |
| `0x4DC2` | `$7E4DC2` | `u16` | `BATTLE_MODE` (`0xFFFF` in battle) | `[emulator-verified]` | R | `ram.py` |
| `0x5D60` | `$7E5D60` | `u16` | `BATTLE_SWIRL_COUNTDOWN` | `[sourced]` | R | `ram.py` |
| `0x5D74` | `$7E5D74` | `u16` | `INPUT_DISABLE_FRAME_COUNTER` | `[emulator-verified]` | R | `ram.py` |
| `0x5DC2` | `$7E5DC2` | `u16` | `USING_DOOR` | `[emulator-verified]` | R | `ram.py` |
| `0x8650` | `$7E8650` | `8×82B` | `WINDOW_STATS` (`+43` `s16` head option, `+45` `s16` last option index, `+47` `s16` selected) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x8958` | `$7E8958` | `s16` | `CURRENT_FOCUS_WINDOW` (`-1`=none, `0`=overworld cmd, `1`=text, `6/7`=equip) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x89CA` | `$7E89CA` | `u16` | `BATTLE_MENU_CURRENT_CHARACTER_ID` (`0`=Ness, `0xFFFF`=none) | `[emulator-verified]` | R | `ram.py` |
| `0x9643` | `$7E9643` | `u16` | `BATTLE_MODE_FLAG` (`1`=in battle) | `[emulator-verified]` | R | `ram.py` |
| `0x9645` | `$7E9645` | `u16` | `TEXT_PROMPT_WAITING_FOR_INPUT` | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x964D` | `$7E964D` | `u16` | `BLINKING_TRIANGLE_FLAG` | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x97F5` | `$7E97F5` | `473B` | `GAME_STATE` (cash `+60`, bank `+64`, party `+122`, leader X/Y `+130/+134`, dir `+138`, style `+142`, count `+174`, `camera_mode` `+176`, `auto_scroll_frames` `+178`, `text_speed` `+193`, timer `+468`) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x99CE` | `$7E99CE` | `6×95B` | `PARTY_CHARACTERS` (level `+5`, exp `+6`, max_hp/pp `+10/+12`, items `+35`, equip[4] `+49` (1-based inv slots), hp/target `+69/+71`, pp/target `+75/+77`) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x9C08` | `$7E9C08` | `128B` | `EVENT_FLAGS` (1024 bits, 1-indexed; verified `0x012`, `0x015`, `0x05E..0x064`, `0x127`, `0x12F`, `0x1A6`, `0x1BC`, `0x1D8`, `0x1DD`) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x9F71` | `$7E9F71` | `u16` | `PAJAMA_FLAG` (`1`->`0` on changing clothes) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x9F8A` | `$7E9F8A` | `u16` | `ENEMIES_IN_BATTLE` (`0x9F8C`: `16×u16` enemy IDs; Starman Jr.=`214`) | `[emulator-verified]` | R | `ram.py` |
| `0x9FAC` | `$7E9FAC` | `32×78B` | `BATTLERS_TABLE` (slots `0..6` allies/NPCs, `8..31` enemies; verified Ness/Pokey/King/Picky/Buzz Buzz/Snake/Crow/Dog/Starman Jr.) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0xA97A` | `$7EA97A` | `u16` | `GIYGAS_PHASE` (`0xFFFF`=defeated) | `[sourced]` | R | `ram.py` |
| `0xB4EB` | `$7EB4EB` | `u32` | `CREDITS_SCROLL_POSITION` | `[sourced]` | R | `ram.py` |
| `0xB539` | `$7EB539` | `u16` | `PIRACY_FLAG` (must be `0` after init) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0xE000` | `$7EE000` | `64×64B` | `LOADED_COLLISION_TILES` (`0x80`=solid) | `[emulator-verified]` | R | `ram.py`, `bot.py` |
| `0x1F800` | `$7FF800` | `1024×u16` | `TILE_COLLISION_BUFFER` (for static ROM global A\* via `0x160000..0x180000`) | `[emulator-verified]` | R | `bot.py` |
