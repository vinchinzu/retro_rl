# RAM map — Mike Tyson's Punch-Out!! (NES)

Sources: Data Crystal, TASVideos MTPO RAM map, and full 14-bout cold power-on verification (`Glass Joe` → `Mike Tyson` → `THE END`).

## Fight / opponent

| Addr | Name | Notes |
|------|------|-------|
| `0x0000` | fight started | `1` in active bout, `252` in World Champion ending/credits |
| `0x0001` | opp id | `0` Glass Joe, `1` Von Kaiser, `2` Piston Honda 1, `3` Don Flamenco 1, `4` King Hippo, `5` Great Tiger, `6` Bald Bull 1, `7` Piston Honda 2, `8` Soda Popinski, `9` Bald Bull 2, `10` Don Flamenco 2, `11` Mr. Sandman, `12` Super Macho Man, `13` Mike Tyson, **`14` World Champion ending / credits** |
| `0x0002` | opp type | sprite/opponent archetype (`0` Glass Joe, `2` Von Kaiser, etc.) |
| `0x0004` | fight flag | `0xFF` in ring, `0x01` between rounds / post-bout / cutscene |
| `0x0005` | knockdown | `0` standing; non-zero while a fighter is down |
| `0x0006` | round | `1`–`3` |
| `0x0039` | opp pattern timer | next action when this hits `0` |
| `0x003A` | opp action id | attack/behavior phase |
| `0x003B` | opp pattern set | Glass Joe: `115` open, **`150` backup/taunt**, `185` attack |
| `0x0090` | opp combat state | distinguishes idle/taunt (`1`, `24`) vs baited/winding up (`5`), hit/stunned (`13`), etc. |

## Little Mac state

| Addr | Name | Notes |
|------|------|-------|
| `0x0050` | Mac action | `1` idle, `3`/`4` dodge right, `5`/`6` dodge left, `7`/`8` block, `9` right body (`A`), `10` left body (`B`), `11` right face (`U+A`), `12` left face (`U+B`), `14` duck (`D/D/-/-/D/D`), star punch / recovery |
| `0x0053` | Mac animation index | increments through dodge/punch script (`7..52` during a dodge; `<=14` fresh dodge vs `>14` mid/late dodge) |

## Clock / meters

| Addr | Name | Notes |
|------|------|-------|
| `0x0300` | clock on | `1` when round clock runs |
| `0x0302` | clock minutes | |
| `0x0304` / `0x0305` | clock display digits | ones/tens of seconds fields |
| `0x0323` / `0x0324` | hearts tens/ones | `0` = pink/tired (cannot punch until dodge/block) |
| `0x034A` | stars raw | value = stars + `0x40` |

## Health & knockdowns

| Addr | Name | Notes |
|------|------|-------|
| `0x0390` | Mac health init | `1` when fight HP live |
| `0x0391` | Mac health | max `0x60` (`96`) |
| `0x0398` / `0x0399` | opp health target/cur | `0x0398` updates immediately on hit; max `0x60` (`96`) |
| `0x03D0` | Mac KDs (round) | `3` = Mac loses by TKO |
| `0x03D1` | opp KDs (bout total) | increments on each real knockdown (required for Bald Bull 2, where normal punches briefly touch `0x0398 == 0` and refill to `8` without knocking him down) |
| `0x03D2` | opp down flag | `0x81` (`129`) while opponent is down |

## Controls verified (NES 9-button mask)

- `B` / `A`: Left / Right body blow
- `UP+B` / `UP+A`: Left / Right face jab
- `LEFT` / `RIGHT`: Dodge left / right (requires rising edge; 2+ release frames between repeated impulses)
- `DOWN`: Hold to block; double-tap (`D/D/-/-/D/D`) to duck (`0x0050 == 14`)
- `START`: Star Punch (requires >= 1 star)
- `SELECT`: Between-rounds heal (once per bout)
- Knockdown get-up: alternating 2-frame `A,A,idle,B,B,idle`
