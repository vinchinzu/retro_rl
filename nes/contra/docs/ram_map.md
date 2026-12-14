# RAM Map — Contra (NES)

Verified against `Contra-Nes` (`nes/contra/roms/Contra.nes`, USA PRG) across a complete cold power-on playthrough of all 8 stages through Island Escape and full Staff Credits (`nes/contra/recordings/contra_full_clean_power_on.json`).

## Core Game, Stage & Ending State

| Address | Size | Meaning | Verified Values |
|---------|------|---------|-----------------|
| `$0008` | 1 | Title/ready flag | `0x50` once title screen settles |
| `$002C` | 1 | Game mode / main routine | `0x00`=title or ending, `0x02`=stage intro, `0x03`=stage load, `0x04`=active play, `0x08`=stage clear, `0x09`=post-Stage-8 cutscene |
| `$002D` | 1 | Sub-mode / sub-routine | During ending (`$0030==8, $002C==0`): `0x01`=Island Explosion & Chopper Escape, `0x02`=Congratulations & Staff Credits |
| `$0030` | 1 | Stage index (0-based) | `0`=Stage 1 Jungle, `1`=Stage 2 Base 1, `2`=Stage 3 Waterfall, `3`=Stage 4 Base 2, `4`=Stage 5 Snow Field, `5`=Stage 6 Energy Zone, `6`=Stage 7 Hangar Zone, `7`=Stage 8 Alien's Lair, `8`=Ending/Credits |
| `$0032` | 1 | P1 reserve lives | `2` (3 lives normal) or `29` (30 lives via Konami Code `U,U,D,D,L,R,L,R,B,A,START`) |
| `$07E2..$07E3` | 2 | P1 score (LE, ×100 pts) | Little-endian 16-bit score divided by 100 (`6840` = `684,000` pts) |

## Universal Progress, Scroll & 3D Base State

Contra NES reuses `$0064:$0065` across all three stage engines:

| Address | Size | Meaning | Notes |
|---------|------|---------|-------|
| `$0064` | 1 | Scroll page high byte / 3D room index | Side-scroll (`1,5,6,7,8`): horizontal page (×256px). Waterfall (`3`): vertical climb page. 3D Base (`2,4`): room index (`0..5` in Base 1, `0..8` in Base 2). |
| `$0065` | 1 | Scroll pixel low byte / 3D corridor walk step | Side-scroll & Waterfall: `(ram[0x64] << 8) \| ram[0x65]` gives total scroll pixels (e.g. Stage 1 boss=`3072`, Stage 3 boss=`2065`, Stage 5 boss=`5120`, Stage 6 boss=`3072`, Stage 7 boss=`3584`, Stage 8 Red Falcon Heart=`2560`). 3D Base: corridor walk step `0..3` when holding `UP` after barrier drops. |
| `$0066..$0067` | 2 | Secondary scroll registers | PPU scroll scratch/registers |
| `$0074` | 1 | 3D Base room entry timer | Counts down (`14 -> 0`) during room walk-in animation |
| `$0086` | 1 | 3D Base barrier / remaining sensors | `>=1` while electric barrier is active (equals remaining sensors, e.g. `4 -> 3 -> 2 -> 1 -> 0` in Base 2 Room 1); `0` once door is open to press `UP` |

## Player 1 State & Weapons

| Address | Size | Meaning | Verified Values |
|---------|------|---------|-----------------|
| `$0090` | 1 | P1 alive / dying state | `0x01`=alive/controllable, `0x02`=dying (triggers on exact hit frame, ~99 frames before `$0032` decrements), `0x00`=respawning |
| `$00AA` | 1 | P1 weapon & rapid bit | Low nibble: `0`=Rifle, `1`=Machine Gun (`M`), `2`=Fireball (`F`), `3`=Spread Gun (`S`), `4`=Laser (`L`). Bit 4 (`+0x10`)=Rapid Fire (`R`), e.g. `0x13`=Rapid Spread Gun, `0x14`=Rapid Laser. |
| `$00B4` | 1 | P1 death / invulnerability flag | Non-zero during death knockback / invulnerability |
| `$00BC` | 1 | P1 crouch / prone flag | `0`=standing, `2`=crouching/prone (required in 3D Base rooms for low `y=112` sensors) |
| `$031A` | 1 | P1 screen Y | Screen pixel Y (`0..223`); standing floor in 3D Base = `168` |
| `$031C..$0323` | 8 | Player bullet screen Y slots | Non-zero while player bullets are in flight |
| `$0334` | 1 | P1 screen X | Screen pixel X (`0..255`). In 3D Base perspective, a back-wall target at `tx` projects to foreground aim X `≈ 128 + (tx - 128) * 2`. |

## Enemy & Boss Arrays (16 Slots)

| Address | Size | Meaning | Notes |
|---------|------|---------|-------|
| `$0324..$0333` | 16 | Enemy screen Y | Used in 3D Base to distinguish low (`y>=108`, crouch-shoot) vs mid (`y~104`, stand) vs high (`y<=92`, jump-shoot) targets |
| `$033E..$034D` | 16 | Enemy screen X | Back-wall target X in 3D Base stages |
| `$04B8..$04C7` | 16 | Enemy state / active flag | `0`=inactive/dead (ignore stale HP in `$0578`), `2`=closed/armored, `3`=opening, `4`=open/vulnerable, `5..10`=exploding |
| `$0578..$0587` | 16 | Enemy HP | `240+` (`0xF0`/`0xF1`)=invincible scenery/barrier; normal enemies `1..2`; sensors `4..16`; mini-bosses/boss cores `32..80` |
