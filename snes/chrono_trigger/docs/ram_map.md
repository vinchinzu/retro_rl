# RAM and ROM layout

Target: headerless Chrono Trigger US v1.0, SHA-1
`de5822f4f2f7a55acb8926d4c0eaa63d5d989312` (4 MiB).
Setup strips a 512-byte copier header, verifies the hash, and keeps the
normalized ROM game-local. Other revisions fail before extraction/play.

WRAM offsets below start at bus `$7E0000`. Field direct-page offsets in
the disassembly need `$0100` added. Read the actual 128 KiB WRAM memory
block; high `get_ram()` aliases are unreliable on this core. Numbers in
offset expressions are hexadecimal.

| Block offset | Meaning | Observations / limits |
|---|---|---|
| `$0100` word | Current location | Power-on through 1000/600 AD, the 2300 AD Factory and the End of Time |
| `$0117`, `$0119` | Field scene flags / brightness | Transition settling |
| `$011F`, `$0129` | Field control / message state | Message state includes dialogue and choices; it is not a general mode enum |
| `$0197` word | Leader object table index | Object ID times two; changes by scene |
| `$1800+slot`, `$1880+slot` words | Field X/Y, divided by 16 for pixels | Directional movement; party object slots at `$0197/0199/019B` |
| `$1600+slot` | Facing 0/1/2/3 = up/down/left/right | NPC interaction |
| `$0283`, `$0285` words | Overworld pixel X/Y | Eight-pixel movement lattice |
| `$027C`, `$027E` | Overworld vehicle mode / Epoch mount state | `$027C`: `1` = boarded control, `8` = Time Gauge dial open; `$027E`: `0` = on foot, `2` = aboard Winged Epoch |
| `$0290`, `$0292` words | Epoch overworld pixel X/Y | Target for boarding in `time_travel` / `fly` |
| `$1BB7` | Time Gauge selected era | `1` = 2300 AD, `2` = 1999 AD, `3` = 1000 AD, `4` = 600 AD, `5` = 12,000 BC |
| `$001D`, `$1BF6` | Overworld brightness / fade bits | Overworld settling |
| `$0500..0503` | NMI trampoline | Menu `5C 0E 84 C2`, field bank `C0`, world bank `C2`, C3 credits/cutscene `5C B3 08 C3` (`C3_NMI`); battle `5C 7C E7 D1`, battle exit `5C C0 F4 D1` |
| `$0067`, `$0F0C` | Menu mode / naming destination | Mode `0D` plus a valid character-name pointer (`$2C23..$2C52`) recognizes naming; `START` retains default names |
| `$2603/2605`, `$2607/2609` words | Persistent Crono HP/max HP, MP/max MP | Updated after combat; stale during battles. Tech MP spending and inn/Enertron restoration observed |
| `$2600+char*50+27/28/29/2A` | Helmet / armor / weapon / accessory | Outfit checks offered inventory and verifies equipped IDs |
| `$2980..2982` | Active party IDs, `80` = empty | Crono `0`, Marle `1`, Lucca `2`, Robo `3`, Frog `4`, Ayla `5`, Magus `6` |
| `$2983..2988` | Reserve party IDs | Entries `< 7`; used by `swap_party` on menu page `$0067 == 7` |
| `$2400..24F1`, `$2500..25F1` | Inventory type / quantity slots | Equipment, consumables, Pendant `D6`, Gate Key `D7`, Seed `D4`, Bike Key `D5`, Dreamstone `DC`, Ruby Knife `E0` |
| `$2C53` three bytes | Gold | Purchases and battle rewards observed |
| `$10000` | Story counter, bus `$7F0000` | Opening `03..0C`; queen rescue `1B`; future arrival `33`; Arris descent `35`; recording `36`; Bike Key `37`; Robo joins `3C`; shutdown `3F`; R-Series won `42`; End of Time arrival `48`; Gaspar party `49`; try-leave `4A`; Spekkio unlocked `4B`; Spekkio intro `4C`; magic learned `4D`; Medina `4E`; Heckran won `51`; 600 AD return `54`; Jerky delivered `57`; Zombor pre-battle `5A`; Denadoro entrance `5D`; Masamune blade (`$50`) `60`; Bent Hilt (`$51`) `69`; Melchior broken sword `6C`; 65M BC `6F..7E` (`$117` Dreamstone `$DC` -> `75`, `$121` Azala/Nizbel -> `7C`); Masamune reforged `81`; Frog joins `84`; Magic Cave `87`; Ozzie `89`; Magus `8A`; wake 65M BC `8D`; Laruba `8E`; Dactyl flight `93`; Tyrano Lair (`96..98`, Black Tyrano `99`); Zeal/Dark Ages (`9F`, Regal Hall `A2`, Pendant charged `A5`, Golem loss `A8`, banished `AB`, Epoch boarded `AE`); Mt. Woe/Ocean Palace (`BA` Giga Gaia, `BB` Ruby Knife, `BD` Dalton, `C9` Golem Twins, `CD` Last Village wake); Blackbird/North Cape/Omen (`D2` laser escape, `D3` Magus spared/joined, `D4` Black Omen rise) |
| `$100A6` | End of Time pillar unlock bits | Bit 0 (`0x01`) = 600 AD Truce Canyon (`0x071`) / 1000 AD Fair (`0x008`); bit 1 (`0x02`) = Medina (`0x024`) / 2300 AD (`0x0D0`/`0x0E3`) / 65M BC (`0x110`) |
| `$10055` bits 7 / 3 | Exhibit open / candy event pending | Announcement opens exhibit; recruitment starts candy wait; release movement during it |
| `$10056` bit 1 | Telepod test complete | Set after Crono's teleport; story remains 0A |
| `$10146` bit 0 | First ambush cleared | False before first battle; set after victory. Event command bit 7 selects `$7F01xx` |
| `$100EC` bits 0 / 4 / 6 | Guardian triggered / corpse examined / rat password learned | Guardian bit is set before the fight; password bit requires catching the rat |
| `$100A4` bit 0; bits 5..7 | Seed obtained; three Arris password switches | Seed exchanged for Bike Key; switches require L+R held with A |
| `$10154` bits 0 / 3 | Johnny introduction / Lab 32 foot crossing enabled | Completing a race attempt enables walking even after a loss |
| `$10058` bits 0 / 2 | Factory security lasers / entry access unlocked | Robo operates the switches; security flag can precede its guard battle |
| `$1005C` bit 5 | Auxiliary console door unlocked | Opens the ladder route to Factory security |
| `$101D0` bits 0 / 1 | Zabie password accepted / shutdown escape completed | X-A-B-Y opens the power core; both bits present after the Factory |
| `$10212/10214/10216` | Zabie local script variables, bus `$7F0212/0214/0216` | X/A/B set the bytes to 1; held button rows stop after acknowledgement, Y requires the persistent password flag |
| `$007E` | Battle NMI mode | Mode 0 is setup; read initialized battler records in modes 1/2 |
| `$AF0A..AF14` | Initial battler identities, FF = unused | Party slots 0..2, enemy slots 3..10; identities survive KOs |
| `$96F5..96FF` | Battler presence | 1 present, 0 removed; field overwrites these, so require battle mode |
| `$5E00+slot*80+4B` | Battler status byte 1 | Bit 1 (`0x02`) = sleep (`sleep_tech` / `no_wake_physical`); `cure_mask` defaults to `0x50` (`0x5E` on Flea/Lavos) |
| `$5E00+slot*80+4C` | Battler status byte 2 | `cure_mask2` defaults to `0` (`0x2F` on Flea/Lavos) |
| `$5E00+slot*80+4D` | Battler speed/haste status | Bit 7 (`0x80`) = Haste (`haste_tech`; `revive_for_haste` reads slot 0 at `$5E4D`) |
| `$5E00+slot*80+4E` | Battler barrier/shield status | Bit 6 (`0x40`) = Barrier, bit 2 (`0x04`) = Shield (`0x44` = both; `revive_after_barrier`, `revive_after_shield`, and `revive_for_haste` read slot 0 at `$5E4E`) |
| `$5E00+slot*80+6C..6F` | Element resistances (`BattlerStats.Unk6C+0..3`) | Indices `0`=Lit, `1`=Shd, `2`=Wat/Ice, `3`=Fir. Bit 7 (`0x80`) or low 6 bits (`0x3F`) == 0 marks immune/absorb; `elem_match` sets `phase2` when all four bytes satisfy `not (r & 0x80) and (r & 0x3F) > 0` |
| `$5E30+slot*80` | Live HP/max HP/MP/max MP, four words | Damage, healing, MP spending, enemy KOs and party defeat |
| `$95D5`, `$95DB`, `$95DC+pc` | Active actor, submenu, command row | Main submenu 0; Attack/Tech/Item rows 0/1/2 |
| `$93EE+pc*7` bit 7 | PC waiting for command | Require a living, present active actor |
| `$1A80+pc*8C` | Twenty seven-byte tech entries per PC slot | ID +0; MP costs for PC slots 0/1/2 at +3/+5/+6; 80+ excludes that slot |
| `$9EE3`, `$9EE5`, `$A099` | Selected tech ID / usability / grading active | Selected-entry copy lags cursor changes; wait before checking unavailable bit 7 |
| `$1580+index*5`, `$95E5`, `$95E6` | Battle item records (`Item_BattleList`) / scroll and cursor | `+0` id, `+1` target mode, `+2` flags (bit 7 unusable), `+3` quantity, `+4` PC mask. Tonics `BD/BE/BF`, Ethers `C0/C1/C2`, Elixir `C3`, HyperEther `C4`, MegaElixir `C5`, Heal `C6`, Revive `C7`, Shelter `C8`, Lapis `CA`, Barrier `CB`, Shield `CC`; filter `qty > 0` and `not (flags & 0x80)` |
| `$9609`, `$960A`, `$9614`, `$99C0+cursor` | Target selector active / mode / cursor / candidate slot | `$960A == 0` marks multi-target confirmation (`multi_ok`); attack, tech and item targets |
| `$101EC` | Last battle result | 0 also precedes combat and can follow escape; 1 on observed defeat |
| `$0000`, `$0008` words | C3 credits gate / progress counter | `c3_credits` requires `word($0000) == 0`; `$0008` must advance across `C3_NMI` frames for the credits streak |
| `$0384` | C3 credits scene argument | Checked against `C3_CREDITS_ARGS = {0x2A, 0x2B, 0x2D, 0x2E, 0x2F}` |
| `$0BE1` word, `$0BE9` | Field credits progress / active flag | `field_credits` requires bank `C0`, not battle/menu/control, and `$0BE9 in (1, 2)` |
| `$1006E` | `ending_variant` (`$7F006E`) | Reported in `Snapshot` and `report.json` |
| `$101F1` bit 2 | `bad_ending` (`$7F01F1.2`) | Clears `core_battle_seen` / `core_boss_ko` in `CompletionTracker` |
| `$0067`, `$0054`, `$0416`, `$0F00`, `$0FC6` | Field menu page / cursor / item scroll / equipment offers / offer count | Normal menu page `0`, outfit page `1`, Item page `2` (cursor index `$0054 + $0416`), End of Time / reserve party select page `07` (close with `B` after settle) |
| `$1040..104A`, `$1000`, `$6E00+item*2` | Shop cursor/count/total/list length, IDs, prices | Mode 0C; UP adds ten, RIGHT adds one; check total before purchase |
| `$0155`, `$1D1E/$1D1F` | Leader level / coordinate masks | Planner uses levels, half-tile shapes and one-way slides |
| `$12000` | Field active object count | Capped at `63` when scanning solid NPCs in `Field.__init__` |
| `$0F00+slot`, `$1100+slot`, `$1B01+slot` | Object enabled / hidden / solid | Exclude party objects; other NPCs can block narrow passages |
| `$0BCB`, `$0BCD` | Field map width/height | Plane export dimensions |
| `$3000`, `$7000`, `$7040`, `$7080`, `$70C0` | Metatiles, attributes A/B, exit indices, treasure mask | Row stride `256`; shapes from `$30C0+tile`; `$70C0` bit 7 clear blocks corner checks (`Field.blocked`) |
| `$4000`, `$5800` | Overworld layer-1 map / metatile map | `$4000`: 96×64 bytes (atlas export); `$5800`: 96×64 metatile grid (`World.prop` indexes `$7000 + meta*2 + (row & 1)`, bits `0..1` solid, bit `2` entrance trigger) |
| `$1B38`, `$7E00` | Overworld entrance count / seven-byte records | Live entrance triggers |

Battle entry runs in C1, but the installed NMI runs in D1. Unknown modes
remain `unknown`; field coordinates are suppressed during combat. `hp` and
`mp` use live battler records in combat, persistent records elsewhere.
`battlers` retains original participants with current HP and presence.

An explicit opening `battle` row requires witnessed enemies, zero HP for
every enemy slot, result 0, a surviving party and settled field control.
The first ambush also requires its event flag. Routed rows can escape
ordinary encounters after enemy HP stalls; boss orders disable that
heuristic because healing/menu recovery can pause damage for longer than
the timer. Guardian requires entering the food locker with control
restored; its victory trace must also contain a zero-HP Guardian (D4).
Neither story 35 nor its pre-battle flag proves a win.
R-Series orders disable escape, prioritize middle enemy slots for area
attacks, and use an Ether when the acting member has fewer than four MP.
Story 42 is assigned after the win; acceptance also requires a victory
trace with all six R-Series (F8) at zero HP. Robo's return briefly displays
an overworld with half-scale coordinates and control disabled; confirm
through this scripted sequence rather than planning overworld movement.

End of Time (`$1D0`): object 12 restores HP/MP; object 28 (Gaspar) opens
party select (`$67 == 07`, close with B after settling) and advances story
`48 -> 49 -> 4B` after stepping toward the stairs (`4A`). Object 25 opens
Spekkio (`$1D1`). Three clockwise wall-hugging laps around Spekkio's room
hit objects `0x10..0x14` (tiles `(5,13)`, `(1,12)`, `(5,3)`, `(13,7)`,
`(9,15)`) and unlock Magic (Lightning 3, Ice 11, Fire 19). Spekkio's first
practice battle has no game-over and restores HP/MP afterwards; `allow_defeat`
and `no_items` avoid wasting the Revive. Gate pillars in `$1D0` require a
held A press (10 frames) to reliably pass `Jump No Confirm`: Medina
`(14,8)`, Truce Canyon 600 AD `(12,7)` (unlocked by taking Telepod Exhibit
object 25, setting `$7F00A6.0`), Mystic Mtn 65M BC `(12,12)`, Proto Dome
`(13,10)`, Bangor Dome `(10,11)`, Guardia Forest `(16,9)`.

Heckran Cave (`$02F`/`$031`): the under-bridge river tunnel in `$031` uses
current slides (`$7000` bits 2..3) requiring running (`B`). Heckran (`$A9`,
2100 HP) counters physical attacks; magic-only (Lightning/Ice/Fire) with
Mid Tonics (`$BE`) and no double-healing (`_pending_heal` recorded on
target confirm) clears him cleanly and sets story `51`. Zenan Bridge (`$087`): Guardia Castle 600 AD kitchen (`$07B`, talk to object 10) queues
the hallway chef handoff (`$078`, `x <= 680`) for Jerky (`$DB`) and a
Power Tab (`$CD`). Turning in Jerky sets story `57` and yields Gold Helm
(`$80`). Zombor's Bottom (`$B3`, 800 HP) triggers a lethal counter on death;
focus Top (`$B4`, 960 HP) first with Ice/Lightning (avoiding Ice on Bottom
and Fire on Top) to clear both halves and reach south 600 AD (`$1F1`).

Porre 600 AD & Denadoro Mountains (`$09C`, `$09D`, `$091..$097`): Porre
Inn (`$09C`, obj 8 behind counter) restores HP/MP for 20g. Porre Market
(`$09D`, obj 8) sells Gold Suit `$61` (1300g), Beret `$7F` (700g), Tonic
`$BD` (10g), Mid Tonic `$BE` (100g), Heal `$C6` (10g), Revive `$C7`
(200g), Shelter `$C8` (150g). Tata's House (`$098`) adds Hero Medal
`$B3`. Denadoro Entrance (`$091`) has a scripted goblin ambush (story
`5D`); take middle exit `[11, 1]` to South Face `$08E` (right exit
`[16, 1]` is a dead-end lower cliff). Climb `$08E -> $092 -> $08F ->
$093 -> $096 -> $090 -> $094 -> $095 -> $08F` west, descend ladder at
`(88, 223)`, and enter Cave of Masamune (`$097`, obj 11 triggers Masa &
Mune). Boss HP from ROM `$CC4700` (23-byte records): Masa `$97` (1000),
Mune `$98` (1000), Masa & Mune `$99` (3600), Nizbel `$9B` (4200), Slash
`$9D`/`$9E` (3200/5200), Flea `$9F` (4120), Magus `$F9` (6666), Nizbel
II `$9C` (6500), Azala `$9A` (2700), Black Tyrano `$BC` (10500).

Battle tech cursor quirk: `DOWN` in the tech submenu (`$95DB == 1`) does
not wrap past the bottom of the list, so pressing `DOWN` alone cannot
select techs above the remembered cursor row. Opt-in
`orders["tech_bounce"]` flips `DOWN`/`UP` when `$9EE3` stops changing
(default `False` preserves the verified 317-row prefix). Opt-in
`orders["pending_heal_frames"]` tunes `_pending_heal` expiration
(default `900`).

- Field Item menu (`use_item` row kind): open menu (`X`), wait
  for `$67 == 0`, press `RIGHT` + `A` to enter Item page (`$67 == 2`),
  move `$54 + $0416` to the item's `$2400` slot index (verified for
  `Shelter` `0xC8` at slot 4 on `0x95`'s Save Point at `(952, 175)`,
  `Special Dialog 40`), confirm with `A`, verify `$2500` stock dropped,
  and close with `B`. Note: persistent `$2400/$2500` is stale mid-battle
  for some consumables (`Mid Tonic`/`Revive`); always read
  `$1580 + i*5` (`+3`) for live battle quantities.

Mid-game verified triggers & coords:
- Cave of Masamune (`$097`): Masa & Mune (`$99`, 3600 HP) defeated via
  Dual Techs (`Fire Whirl 60`, `Antipode 72`); talking to `obj 10`
  `(136, 111)` claims **Broken Masamune** (`$50`), warps to `$1F1`
  (`story=0x60`, `+1900g`).
- Tata's House (`$098`): `obj 9` gives **Hero Medal** (`$B3`,
  `story=0x66`).
- Cursed Woods (`$08C`): `obj 10` `(146, 112)` enters Frog's Burrow
  (`$08D`). Talk `obj 9` -> `obj 4` -> `obj 10` (chest) for **Bent
  Hilt** (`$51`, `story=0x69`).
- Truce Canyon (`$071`): `obj 11` `(136, 127)` enters EoT (`$1D0`).
- Melchior's Kitchen (`$028`): `obj 8` `(648, 383)` sets `story=0x6C`.
- 65M BC Mystic Mtn (`$110 -> $111 -> $112 -> $1F3`): EoT pillar
  `(200, 199)` immediately enters the `$111` Reptite ambush with Ayla;
  use `confirm` to `location: 0x111`, then `go` to resolve combat
  (`story=0x6F`). Return portal in `$110` is `obj 10` `(168, 125)` with
  `reach: 120`.
- Ioka Party (`$118`, entered via Chief's Hut `$113` `obj 6`): local vars
  at `$7F0200 + 2*var` (`0x12`=`$7F0224` Marle state, `0x14`=`$7F0228`
  Lucca state, `0x0A`=`$7F0214`, `0x0B`=`$7F0216`). Sequence: talk `obj 3`
  -> `obj 4` -> `obj 3` -> `obj 6` (until `$7F0216 & 2`) -> `obj 3`
  (until `$7F0214 != 0`, settle) -> `obj 6` (`msg=6`) -> `press A` with
  `pulse: True, period: 6` (soup contest `Object 07`, `story=0x72`) ->
  `confirm` to `$113` (`story=0x75`, Dreamstone `$DC`).
- Ayla & Frog party-select menus (`$67 == 0x07` in `$113` and `$8D`):
  wait `90` frames, then `B -> wait 40 -> A -> confirm` cleanly exits
  keeping the active party (`[0, 5, 1]` and `[0, 4, 1]`).
- Forest Maze (`$11A`): talk Kino `obj 19` (`story=0x7B`); cross upper
  hollow log via `[568, 263]` + `RIGHT` x120; cross lower diagonal log
  via `[744, 687]` + `LEFT 20 -> DOWN 40 -> LEFT 100`; exit `[6, 47]`.
- Reptite Lair (`$11B..$121`): in `$11C`, `talk obj 14` `(536, 207)`
  jumps deterministically to `$11D` (bypassing random weevil digging in
  `Object 0D`). `$11D` `obj 20` -> `$11E` `obj 21` -> `$11F` exit
  `[29, 44]` -> `$120` Save Point `(216, 463)` (`Shelter $C8`) -> `$121`
  Nizbel (`$9B`, 4200 HP; Crono Lightning `3` drops def to 33, returns
  to `$113` with Gate Key `$D7`, `story=0x7C`).
- Masamune reforge (`$28 -> $29 -> $28`): talking to Melchior `obj 8`
  consumes `$50/$51/$DC` and sends Lucca to forge `$29`; talk `obj 8`
  inside `$29` to receive Masamune `$52` (`story=0x81`).
- Frog joins (`$8D`, `obj 4`, `story=0x84`) -> Magic Cave (`$A3`,
  cutscene opens `$A4`, `story=0x87`, Masamune auto-equipped as weapon
  `$3D` on Frog). In `$A4`, bat `obj 19` at `(315, 197)` can surround
  `(312, 194)` after fleeing; chained `UP` `via` waypoints
  `[[312,194,"UP"], [312,175,"UP"], [312,159,"UP"], [312,143,"UP"]]`
  escape cleanly to `$1F1 -> $A5 -> $A6` (`story=0x88`).
- Magus's Castle (`$A6`): right wing `$AB -> $7D -> $AD` (Flea `$9F`),
  left wing `$1D5 -> $A9` (Slash `$9D/$9E`), [ROM-derived onward path](dossier.md)
  via `$AA` and pits `$A8` to Ozzie `$AE`, stairs `$1BF`, Magus `$F9` in
  `$AC`. Pending natural-entry verification.
- Masa & Mune (`$99`, 3600 HP): conserving Mid Tonics in Denadoro
  (`mid_tonic_missing: 170`) enters `$97` with `27` Mid Tonics;
  `Slash (2)`-first dissipates tornado energy while `mid_tonic_missing: 0`
  and `heal_below: 70` keeps party above AoE KO (5/5 across offsets).
  Goal requires `y_min: 580` so the mountain landing settles before
  overworld pathing.

## Late-game event flags (`$7F0000 + offset`)

Flags checked by `route.py` (`flag` / `flag_clear` goal predicates). Event
block offsets below are relative to `$7F0000` (`$10000 + offset` in the
128 KiB WRAM block).

| Segment | Offset & mask | Meaning |
|---|---|---|
| Shared save points | `$1CF` bit 7 (`0x80`) | Standing on an active save point (Slash, Ozzie, Tyrano `0x130`/`0x12F`, Mt. Woe `0x188`/`0x189`, Ocean Palace `0x19A`/`0x19D`) |
| Magus's Castle | `$0A3` bits `1/2/3/4/5/6` (`0x02/04/08/10/20/40`) | Foyer fight (`0x02`), Slash defeated (`0x04`), Flea defeated (`0x08`), Slash wing visited (`0x10`), Flea wing visited (`0x20`), Slash ambush cleared (`0x40`) |
| Magus's Castle | `$0AC` bit 0 (`0x01`) | Right-wing Shadows (`AB_Shadows`) defeated |
| Tyrano Lair | `$05C` bit 4 (`0x10`); `$057` bit 3 (`0x08`) | Tyrano mouth opened (`TyrMouthOpen`); Lair Ruins cutscene (`LairRuinsScene`) |
| Tyrano Lair | `$0ED` bits `6/7` (`0x40/0x80`); `$0EE` bit 3 (`0x08`) | Left storeroom skull switch (`0x40`), right storeroom switch (`0x80`), throne room scene (`0x08`) |
| Zeal / Dark Ages | `$0F4` bits `4/7` (`0x10/0x80`) | Schala's room scene (`0x10`), Regal Hall door unlocked (`0x80`) |
| Zeal / Keeper's Dome | `$0EC` bit 3 (`0x08`); `$0EE` bits `1/7` (`0x02/0x80`) | Keeper's corridor sparkle 13 (`0x08`), Epoch inspected (`0x02`), Epoch named (`0x80`) |
| Ocean Palace | `$162` bits `0/2/4/5/7` (`0x01/04/10/20/80`) | Forward switch (`0x01`), east switch (`0x04`), left switch (`0x10`), right switch (`0x20`), center switch (`0x80`) |
| Blackbird | `$0AF` bits `0/1/2/6` (`0x01/02/04/40`) | Party PC chest 1/2/3 (`0x01/02/04`), captured by Elder (`0x40`) |
| Blackbird | `$0BA` bits `1/2` (`0x02/04`); `$0D2` bit 3 (`0x08`) | Items chest (`0x02`), gold chest (`0x04`), Dalton Plus defeated (`0x08`) |
| Pre-Lavos | `$1D2` bit 0 (`0x01`); `$19C` bit 2 (`0x04`) | Porre 600 AD White Mail chest charged; Guardia Forest pyramid opened |
| Pre-Lavos | `$214` bit 0 (`0x01`); `$20E` bit 0 (`0x01`) | Arris Dome sealed room unlocked; Trann Dome sealed room unlocked |
| Ending | `$06D` bits `3/7` (`0x08/0x80`) | Telepod farewell (`0x08`), Epoch crashed into Lavos (`0x80`) |
| Ending | `$06F` bits `0..3` (`0x01/02/04/08`) | Millennial Fair square farewells: Robo, Frog, Ayla, Magus |
| Ending (EoT local) | `$216/21A/21C/21E` bit 0 (`0x01`) | Local script vars in Ending EoT (`0x054`): Gaspar, Ayla, Robo, Frog |

Note: Queen's chapter also checks `$0A0` bit 5 (`ChamberGuard`) and `$0FF`
bits `1/2/4` (Cathedral switch / organs).

## `CompletionTracker` & ending detection (`ram.py`)

`CompletionTracker` latches campaign completion strictly from RAM:

- **Core boss phase (`0x1DF`)**: requires `battle` mode with enemy slots
  (`slot >= 3`) containing `CORE_ENEMIES = {0xCE, 0xED, 0xEF}`. Sets
  `core_boss_ko` once `CORE_TRUE_BOSS = 0xEF` reaches `hp == 0` with at
  least one living, present PC (`slot < 3`). Defeat, `last_battle_result == 1`,
  location `0x1F7`, or `bad_ending` (`$7F01F1.2`) clears the latch.
- **Victory latch (`0x052`)**: `lavos_core_won` latches once
  `core_boss_ko`, `not battle`, `last_battle_result == 0`, and
  `location == 0x052` (records `lavos_core_won_frame`).
- **Sustained credits**: after `lavos_core_won`, `credits_active` is true on
  either:
  - `field_credits`: bank `C0`, not battle/menu/control, `$0BE9 in (1, 2)`
    (progress word at `$0BE1`).
  - `c3_credits`: `nmi == C3_NMI` (`5c b3 08 c3`),
    `$0384 in C3_CREDITS_ARGS` (`{0x2A, 0x2B, 0x2D, 0x2E, 0x2F}`), and
    `word($0000) == 0` (progress word at `$0008`; unchanged `$0008` resets
    the streak).
- Reaching `CREDITS_MIN_FRAMES = 120` consecutive active frames latches
  `game_complete = True` and `game_complete_frame`. `report.json` emits
  `game_complete`, `lavos_core_won`, `lavos_core_won_frame`,
  `credits_start_frame`, `game_complete_frame`, and `ending_variant`
  (`$7F006E`).

## Row kinds & battle-order controls (`bot.py`)

In addition to legacy opening rows (`walk`, `touch`, `interact`, `confirm`,
`press`, `wait`, `battle`) and routed rows (`exit`, `go`, `talk`, `shop`,
`outfit`), `Runner.play_row` supports:

- `use_item`: opens field Item page (`$0067 == 2`), steers `$0054 + $0416`
  to `row["item"]`, confirms usage, verifies `$2500` decreased, closes menu.
- `time_travel`: boards Epoch via `$0290/$0292` if needed, opens Time
  Gauge (`Y`, `$027C == 8`), steers `$1BB7` to `row["era"]`, confirms (`A`).
- `fly`: boards Winged Epoch (`$027E == 2`, `$027C == 1`), flies to `at`
  or `tile*16+8`, and lands (`A`) with expanding fallback offsets on retry.
  `go`/`exit` also accept `"fly": true` to bypass `World.free`.
- `swap_party`: opens/uses party select (`$0067 == 7`) and swaps reserve
  IDs (`$2983..2988`) into active slots (`$2980..2982`).

Key `orders` keys in `Runner.choose` / `fight` / `command`:
- **Targeting / cursor**: `focus`, `slots`, `tag_all`, `tag_high`,
  `finish_below`, `fix_target`, `tech_bounce` (default `False`), `wait_dual`.
- **Element / offense**: `spend`, `techs`, `phase2_techs`, `opener_techs`,
  `opener_attack`, `dps_slots`, `elem_match`, `elem_pass`, `elem_rotator`,
  `sleep_tech`, `sleep_min`, `no_physical`, `no_wake_physical`, `pass_no_tech`.
  Default maps: `HEALS = {1: (12, 9), 3: (29, 26), 4: (36, 33), 5: (41,)}`,
  `STRIKES = {0: (4, 1, 2), 1: (11,), 2: (19, 17), 3: (27, 25), 4: (35, 34), 5: (48, 42, 43), 6: (50, 51)}`,
  `TECH_ELEM = {2: 0, 3: 0, 5: 0, 11: 2, 14: 2, 17: 3, 19: 3, 22: 3, 35: 2, 37: 2, 49: 0, 50: 2, 51: 3, 52: 1, 54: 1, 56: 1}`.
  Special tech IDs checked directly: `13` (Haste), `15` (Cure II), `16` (Life),
  `53` (Magic Wall), `>= 57` (dual techs for `wait_dual`).
- **Healing / items / buffs / cures**: `heal_below`, `anchor_heal_below`,
  `phase2_heal_below`, `heal_techs`, `heal_tech_map`, `items_before_heal_techs`,
  `no_double_heal`, `strict_pending_heal`, `pending_heal_frames` (default `900`),
  `mid_tonic_missing` (default `120`), `mop_up` (default `True`),
  `lapis_below`, `save_lapis`, `allow_elixir`, `no_items`, `ether_below`,
  `big_ether_first`, `ether_before_revive`, `revive_min_hp`, `revive_after_ko`,
  `revive_after_barrier`, `revive_after_shield`, `revive_for_haste`,
  `revive_slots`, `phase2_revive`, `revive_tech`, `barrier_item`,
  `barrier_tech`, `barrier_phase2`, `barrier_slots`, `barrier_min_hp`,
  `shield_item`, `shield_phase2`, `shield_actor`, `shield_slots`,
  `haste_tech`, `haste_slots`, `cure_poison`, `cure_poison_phase2`,
  `cure_mask`, `cure_mask2`.
- **Escape / defeat**: `escape` (default `True`), `stall` (default `2400`),
  `flee`, `allow_defeat`.

Goal keys (`GOAL_KEYS`) beyond `Snapshot` fields: `story_min`,
`party_contains`, `item_contains`, `item_min`, `flag`, `flag_clear`, `rested`,
`x_min`, `x_max`, `y_min`, `y_max`, `lavos_core_won`, `game_complete`.

## Verification state

Verified **M7** (`m7_poweron` + `m7_replay`): full 1,303-row continuous
power-on dry run (`0` state loads, `0` RAM writes, `2,594,158` frames,
`lavos_core_won_frame=2,571,623`, `credits_start_frame=2,594,020`,
`game_complete_frame=2,594,139`, `ending_variant=2`), plus bit-for-bit
power-on input-tape replay parity across `frames`, completion frames,
`ending_variant`, `final` snapshot, `25,741` battle events, and
`final.png` SHA-256 (`5f2b6bb1499564f4...`). `battles.json` records combat
changes with frame numbers.

ROM file offsets: location headers at `$360000`, 512 records of 14 bytes;
exit offsets and seven-byte records in bank `$250000`, 513 pointers. Export
validates pointer ordering, record alignment, and ROM identity.

Primary sources consulted (development references, no runtime dependency):

- [ChronoRET engine RAM and ROM structures](https://github.com/ThisIsAkill/ChronoRET/blob/1ac6f9043646129b74559490556f9f47c9c4f04b/asm/include/ram_engine.inc).
- [ChronoRET battle RAM structures](https://github.com/ThisIsAkill/ChronoRET/blob/1ac6f9043646129b74559490556f9f47c9c4f04b/asm/include/ram_battle.inc)
  and [battle NMI installation](https://github.com/ThisIsAkill/ChronoRET/blob/1ac6f9043646129b74559490556f9f47c9c4f04b/asm/bankD1/bankD1.asm).
- [ChronoRET menu/overworld structures](https://github.com/ThisIsAkill/ChronoRET/blob/1ac6f9043646129b74559490556f9f47c9c4f04b/asm/include/ram_menu.inc).
- [Temporal Redux character and flag definitions](https://github.com/OnemusCT/temporal-redux/blob/d8d4e38c0bf08b51a29441ef7ea2a489d63da58f/sourcefiles/practice/memorylocationdefs.py).
- [Temporal Redux event decoder](https://github.com/OnemusCT/temporal-redux/blob/d8d4e38c0bf08b51a29441ef7ea2a489d63da58f/sourcefiles/jetsoftime/ctevent.py),
  used locally to inspect the fair announcement, candy, telepod, pendant,
  first-gate, and canyon ambush events. The flags above were then observed
  in the ROM run.

Optional development clones live under ignored `refs/`. No third-party
source is vendored into the bot; map layouts are implemented from these
documented structures and checked against the local ROM.
