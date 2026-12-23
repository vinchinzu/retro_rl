# M7 route research for agy

## Target and shortest route candidate

US 1.0, headerless SHA-1 `de5822f4f2f7a55acb8926d4c0eaa63d5d989312`
([ROM check](../maps.py)). Preserve the default-name, power-on New Game
prefix through [MagusSettle](STATUS.md). Budget 18m25s wall for that prefix
alone on the recorded machine. Six remaining splits are proposed in
[the plan](plan.md). Measure their cost from successful suffix logs before
estimating the full runtime.

Test the [winged Epoch approach to 1999](https://gamefaqs.gamespot.com/snes/563538-chrono-trigger/faqs/47580)
first to bypass the shell. This is normal story travel. Defer Black Omen,
revival and side quests unless survival or damage requires them. The finish
requires a witnessed final Core win followed by sustained ending credits.
No New Game+, state loads or writes in the continuous attempt.

## RAM evidence and ROM route

Offsets relative to 7E0000, hex. See [RAM notes](ram_map.md) for details.

| Offset | Meaning | Confidence and evidence |
|---|---|---|
| 0100 u16, 011F/0129 u8 | Location, control/message | [emulator-verified] [r6](STATUS.md) |
| 0197 u16, 1800/1880 + slot u16 | Leader index, X/Y in sixteenths of pixels | [emulator-verified] [field observations](ram_map.md) |
| 10000 u8 | Story through 88 | [emulator-verified] [r6](STATUS.md) |
| AF0A..AF14 u8, 5E30 + slot × 80 u16 | Battler ID, current HP | [emulator-verified] [battle observations](ram_map.md) |
| 100A3 u8 | Wing and fight masks below | [sourced] local US event scripts A6/A9/AD |
| Unknown | RNG, final death and sustained credits indicators | Verify in traces against [ChronoRET](https://github.com/ThisIsAkill/ChronoRET) |

For geometry use the [existing atlas](../maps/README.md) and
[annotated dungeon maps](https://fantasyanime.com/squaresoft/ctmaps_dungeon2.htm)
for Magus, Tyrano and Ocean Palace. For event logic run from repo root:

```bash
export QT_QPA_PLATFORM=offscreen
for room in 0xa6 0xa9 0xad 0xa8 0xae 0x1bf 0xac 0x1db 0x1cc; do
  echo "$room"
  uv run python -m snes.chrono_trigger.dev script "$room" |
    grep -E ' A3 |Change Location|Assign Storyline|Load Enemy|Battle '
done
```

These observations come from [dev.py](../dev.py) using
[Temporal Redux](https://github.com/OnemusCT/temporal-redux) on the checked
ROM. Numbers before commands are decimal script offsets. Treat branches as
hypotheses until observed. [Castle walkthrough](https://www.thonky.com/chrono-trigger/magus-castle)
explains the two visits to the foyer sparkle.

| Step | ROM evidence | Candidate stop |
|---|---|---|
| A6 → 1D5 → A9, return, AB → 7D → AD, return | A9 @806 sets A3 bit 4, AD @552 sets bit 5 | Observe 10 and 20 separately before leaving each wing |
| Touch foyer sparkle | A6 @1374 sets bit 1 **before** battle @1377 | Win and regain control with 02 set |
| Revisit Slash then Flea | A9 @1415 sets bit 2, AD @1375 sets bit 3 | Prove each victory and 04 then 08 |
| Touch sparkle again | A6 @1209 changes to AA | Require settled AA |
| AA → A7 → B0 → A8 → 1BE → AF → 1D6 → AE | [Static exit table](../maps/README.md), forward tiles in order (38,4), (39,4), (23,3), (58,3), (23,3), (54,4), (38,4) decimal | Verify each destination. A8 pit scripts point to raw 03D7, investigate 1D7 on falls |
| Ozzie → stairs → sanctum | AE @1585 writes story 89, @1064 raw 05BF. Static 1BF exit (15,29) → AC | Observe 89 and 1BF, then AC |
| Magus | AC @924 loads F9, @1410 battle, @1779 story 8A, @1783 raw 030F | F9 defeated, story 8A, confirm actual next scene and first playable prehistoric state |

Decode packed destination with `raw & 0x1ff` and retain high bits for inspection.
The current [flag goal](../bot.py) tests **any** masked bit. A single
`[0xA3, 0x30]` cannot prove both visits. Check each separately.

## Boss decisions

Use the [castle tactics](https://www.thonky.com/chrono-trigger/magus-castle)
and [ROM HP records](ram_map.md). Disable escape. Trace Slash 9D → 9E
as two phases, distinguish the decoy from Flea 9F, monitor MP and confusion,
and target the switches around Ozzie. Test Frog's Masamune and match magic
to Magus's barrier only after identifying the live element. Heal or wait
when the party lacks a match. Verify damage from HP deltas. For later
bosses extract IDs, phases and counters before implementing orders.
Remaining phase bytes, status timers and targetability are unknown.

## Control and emulator traps

Use [local input rules](../AGENTS.md). Wait out scripted loss of control,
settle menus and use START for names. Do not infer passability from tile
color. Keep the reference core. Alternate-core parity and opposite-direction
handling are unverified.

## First verification trace

At the last approach to A9, log up to 600 frames around the visit trigger
with location, leader XY, control, message and A3 before/after. Expect bit
4 without bit 2 on first visit. If absent, inspect the containing function
and trigger coordinates before testing another path. Repeat at AD for bit 5.
Keep findings separate from [verified progress](STATUS.md).
