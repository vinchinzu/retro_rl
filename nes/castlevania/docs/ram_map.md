# RAM Map — Castlevania (NES)

Empirically verified on `Castlevania-Nes` (`fceumm` via `stable-retro`) across a full cold power-on clear of Stages 1–6 (Blocks 1–18), Dracula Form 1 & Form 2, Castle Collapse, and full Staff Credits.

## Core Addresses

| Address | Constant (`ram.py`) | Size / Format | Verified Meaning |
|---------|---------------------|---------------|------------------|
| `$0018` | `ADDR_GAME_MODE` | 1B enum | `0x00` boot, `0x01` title, `0x03` intro, `0x04` stage-map cutscene, `0x05` active gameplay, `0x06` death, `0x08` interior door cutscene, `0x0A` front gate cutscene, `0x0C` Magic Crystal stage-clear tally, `0x0F` Ending (Castle Collapse + Staff Credits) |
| `$0019` | `ADDR_SUB_MODE` | 1B enum | In mode `0x05`: `0x06` = active playable control. In mode `0x0F`: `0x00..0x04` = Castle Collapse, `0x05..0x09` = Staff Credits cards, `0x0A` = final `"THANK YOU FOR PLAYING."` screen |
| `$0028` | `ADDR_STAGE` | 1B uint | Block index: `0` Courtyard, `1..3` Stage 1 (Phantom Bat), `4..6` Stage 2 (Queen Medusa), `7..9` Stage 3 (Mummy Men), `10..12` Stage 4 (Frankenstein & Igor), `13..15` Stage 5 (Grim Reaper / Death), `16..18` Stage 6 (Count Dracula + Spirit of Dracula) |
| `$002A` | `ADDR_LIVES` | 1B uint | Total lives including current life (`4` at power-on; increments on 1UPs at 30k, 80k, 130k) |
| `$003D` | `ADDR_ON_STAIRS` | 1B flags | Bit 7 (`0x80`) = Simon is on stairs (also used transiently on moving platforms in Stage 4) |
| `$003F` | `ADDR_PLAYER_Y` | 1B uint | Simon vertical screen coordinate (`0..240`, smaller = higher; `176` = standard boss arena floor) |
| `$0040` | `ADDR_PLAYER_X_LO` | 1B uint | Simon horizontal world X low byte (`wx = (ram[0x41] << 8) \| ram[0x40]`) |
| `$0041` | `ADDR_PLAYER_X_HI` | 1B uint | Simon horizontal world X high byte (screen/page index) |
| `$0042`–`$0043` | `ADDR_TIMER_LO` / `HI` | 2B BCD | 3-digit stage countdown timer (`read_timer`) |
| `$0044` | `ADDR_HEALTH_HUD` | 1B uint | Animated HUD health bar (ticks toward `$0045`) |
| `$0045` | `ADDR_HEALTH` | 1B uint | Simon actual HP (`0..64` / `0x00..0x40`; values `> 64` indicate unsigned underflow on lethal overkill) |
| `$0046` | `ADDR_SUBROOM` | 1B uint | Sub-room / vertical floor index within the current block |
| `$005B` | `ADDR_INVULN` | 1B uint | Post-hit invulnerability timer (`> 0` while flashing) |
| `$0064` | `ADDR_MULTISHOT` | 1B uint | Subweapon shot multiplier (`0` single, `1` Double Shot `II`, `2` Triple Shot `III`) |
| `$0070` | `ADDR_WHIP_LEVEL` | 1B uint | Whip upgrade (`0` Leather, `1` Short Chain, `2` Long Morning Star) |
| `$0071` | `ADDR_HEARTS` | 1B uint | Heart ammunition count (binary `0..99`) |
| `$015B` | `ADDR_SUBWEAPON` | 1B enum | Active subweapon (`0x00` none, `0x08` Dagger, `0x09` Axe, `0x0B` Holy Water, `0x0D` Cross, `0x0F` Stopwatch) |
| `$01A9` | `ADDR_BOSS_HP` | 1B uint | Active boss HP (`0..64` / `0x00..0x40`; values `> 64` indicate unsigned underflow on overkill) |
| `$0354`–`$0363` | Object Y table | 16B | Active sprite Y coordinates (slot 0 = Simon; slot 7 `$035B` = Dracula Form 1 & Form 2 body Y) |
| `$038C`–`$039B` | Object X table | 16B | Active sprite screen X coordinates (slot 0 = Simon; slot 7 `$0393` = Dracula Form 1 & Form 2 body X; slot 8 `$0394` = Spirit of Dracula head X) |
| `$07FC`–`$07FE` | `ADDR_SCORE_LO/MID/HI` | 3B BCD | 6-digit little-endian BCD score (`$07FE` hundred-thousands/ten-thousands, `$07FD` thousands/hundreds, `$07FC` tens/ones; decoded by `read_score`) |

## Gameplay Mechanics Notes

- **Magic Crystal drop**: Defeating any stage boss (`$01A9 == 0`) drops the Magic Crystal at screen center `wx % 256 == 128` (`(wx & ~0xFF) + 128`). Grabbing it enters `mode = 0x0C` (stage-clear tally), then advances to the next stage map cutscene (or `mode = 0x0F` after Stage 6 Spirit of Dracula).
- **Lethal overkill underflow**: Taking damage larger than remaining HP wraps `$0045` to `> 64` (e.g. `248`) briefly before entering death mode `0x06`. Always treat `hp == 0 or hp > 64` as dead.
- **Holy Water stunlock**: Holy Water (`$015B = 0x0B`) freezes both Grim Reaper (Death) and Spirit of Dracula (Form 2) in place while burning them, allowing clean zero-hit kills when combined with Morning Star apex jump-whips.
