# Campaign plan for a Clean M7 dry run

## Next session for agy

**M8 is verified complete!** Both the reworked continuous fresh power-on
dry run (`m7_rework_poweron`, `2,144,088` frames = `09:55:34` emulated,
saving **450,070 frames / 2.08 hours** over `m7_poweron`), the bit-for-bit
power-on input-tape replay (`m7_rework_replay`, `123,585` RLE rows), and
the verified sub-10hr 1080p60 H.264+AAC audiovisual MP4
(`snes/chrono_trigger/recordings/m7_rework_poweron/chrono_trigger_sub10h.mp4`,
`07:40:54` / `1,659,238` frames, `5.5 GiB`, `frame_count_matches=true`,
`has_audio=true`, SHA-256 `46450b73...`) are verified on disk.

Optional future follow-ups:
- Render an archival 1:1 `--mode 1x` (`09:55:34`) MP4 with `render_parallel.py`
  if a non-sped-up copy is ever wanted.
- Optional route optimizations (e.g., Lab 32 Jet Bike race win, fewer Giant's
  Claw passes, or Black Omen / Crono revival Ending #1).

## Shorten the authoring loop

1. **Read events before moving.** Use the existing 512-location graph,
   atlas and script decoder. For the next dungeon only, batch the decoder
   in [dev.py](../dev.py) if repeated lookups slow progress. Join by
   location and event ID. Keep object/function, guards, coordinates,
   flag writes, enemy loads, battles and scripted destinations with offsets
   under ignored `maps/generated/`. Validate against A6 → AA and AE → 1BF,
   both missed by static exits. Keep uncertain branches visible. Skip a
   general map editor or new pathfinder.
2. **Prove one transition.** Try a short JSON suffix with `dev scout`,
   add `--picks` for combat. For a missed trigger compare expected vs
   observed flag, XY and control. For a blocked path inspect atlas and
   NPCs, then try one reachable `via`. After two failures with the same
   symptom, inspect the responsible script or combat trace before retrying.
   Reserve `explore` for unknown geometry. Record failed hypotheses here.
3. **Chain the result.** Put stable rows in [route.py](../route.py).
   Use `run --from FIRST_NEW_ROW --until LAST_NEW_ROW --output PATH`
   with actual row IDs and a fresh game-local recordings directory.
   Check the predecessor pin provenance first. Runner saves pins by row ID
   even with separate outputs. Keep practice names distinct and avoid
   overwriting trusted pins. Repeat risky fights at three short input
   offsets, then chain from the prior milestone without an intervening
   load. Log HP/MP, party, stock, gold, frames and wall time at each split.
4. **Batch long checks.** Schedule power-on and input-tape checks after a
   stable chapter or a change affecting earlier rows. Compare r6 frames and
   inventory at MagusSettle. Investigate the first divergence. Track minutes
   per accepted transition, failed scouts and time spent replaying prefixes
   for the castle versus Tyrano. Optimize whichever dominates.

## Remaining splits and acceptance evidence

Each split belongs in `route.ROUTE`. Names below are proposed milestones.
Require a bounded timeout and observed stop for each transition. Use
[the walkthrough](https://shrines.rpgclassics.com/snes/ct/walktext.shtml)
to order events and the [dossier](dossier.md) to check them against the ROM.

| Split | Route work | Accept when |
|---|---|---|
| Castle | Foyer, Slash, Flea, traps, Ozzie, Magus | F9 defeated, story 8A witnessed, prehistoric control restored |
| Tyrano | Dactyl Nest, Ayla, Nizbel II, Azala and Black Tyrano | Victories logged and party reaches playable 12000 BC |
| Zeal | First Zeal visit, charged Pendant, banishment, Keeper's Dome in 2300 AD | Epoch travel returns party to 12000 BC |
| Palace | Mt. Woe, Giga Gaia, rescue, Ocean Palace, Golem Twins, scripted Lavos loss | Only expected loss accepted, changed party and playable aftermath confirmed |
| Flight | Survivor sequence, Blackbird inventory recovery, Dalton, wings | Verify party, gear and operational flying Epoch before choosing 1999 |
| Ending | Test Epoch crash first, inner Lavos, Core, ending dialogue | Final win plus credits detector below passes |

If direct Lavos fails, classify the first wipe by opener damage, attrition
or insufficient damage during the vulnerable window. Test gear, recovery
or target order respectively from the same predecessor. Buy or collect only
the missing resources before adding a leveling or revival detour.

## Close M2 early and prove M7

- [bot.py](../bot.py) hardcodes `game_complete: False`. Inspect 1DB
  (battle @1236) and follow the winning branch into the selected ending.
  Trace the credits scene dispatch and stable RAM signature. Location 1CC
  alone is unsafe. Its script also routes castle scenes. Check actual
  game-over separately from the Ocean Palace loss.
- Add a latched final-victory then credits check in the existing RAM/Runner
  code. Start with 120 consecutive credits frames and calibrate on trace.
  Test negatives for opening, castle, scripted loss, ordinary wipe, bad
  ending and Core win without credits. Require positive ending evidence
  with frame numbers. Keep partial route success independent of completion.
- M3–M5 require repeatable isolated, natural-entry and chained clears.
  For M6 audit every required row, timeout and stop through credits.
  Extend [the ROM test](../tests/test_opening_rom.py) through the finish.
  Run `QT_QPA_PLATFORM=offscreen uv run pytest snes/chrono_trigger/tests -m rom -q`.
- For M7 require one fresh power-on New Game session, every row passed,
  final victory and credits observed, zero loads, writes, resets during play
  or manual interventions. Retain report, battles, input tape and final
  frame. Replay the tape from power-on and compare terminal evidence.
  Update STATUS only on observed results. Capture is M8.

## Engine residuals

- `Item_BattleList` (`$1580 + i*5`) now filters `qty > 0` (`+3`) and
  `not (flags & 0x80)` (`+2`) so exhausted or unusable items (e.g. Revive)
  cannot loop command selection.
- Optional battle order flags added: `allow_defeat` (Spekkio's no-game-over
  first fight), `no_items` (preserve Revive during scripted loss),
  `heal_techs` (disable tiny single-target `Aura` in favor of Mid Tonics),
  `no_double_heal` (tracks confirmed heal targets via `_pending_heal` until
  HP rises or 900 frames elapse), and `mid_tonic_missing` (threshold above
  which Mid Tonics are preferred over Tonics; default 120 preserves the
  verified 218-row `route-factory` prefix exactly).
- End of Time gate pillars require a 10-frame held `A` press to reliably
  pass `Jump No Confirm` (2-frame pulses can miss the polling loop).
- Heckran Cave's underground river tunnel (`$031`) contains current slides
  (`$7000` bits 2..3) requiring running (`B`) past the choke points.
- Reuse DenShelter and RepShelter for field item use at save points.
- R-Series starts with low MP after the Factory guards. Its battle orders
  use Cyclone / Flame Toss, Ethers below four MP, and enemy slot priorities.
  The controller does not coordinate readiness for dual techs; allowing
  Fire Whirl lost the full power-on fight despite narrower practice wins.
  Keep resource checks when extending the natural predecessor.
- At MagusSettle the recorded stock includes BE ×5, BD ×11 and C7 ×3.
  Check remaining supplies after each wing before routing a shop detour.
- Lab 32 uses the foot crossing after a race attempt. A direct race win
  remains unverified and is optional route optimization.
- The Factory's X-A-B-Y checks need held inputs until acknowledgement;
  two-frame pulses can miss the script's polling loop. Local variables
  `$7F0212/0214/0216` acknowledge X/A/B; `$7F01D0.0` proves the full code.
- After carrying Robo, an overworld appears with half-scale coordinates
  and control disabled. The recovery row only confirms through the whole
  scripted return and gate trip; trying to navigate there finds no path.
- Dialogue currently confirms A; a row can pulse a direction, but reliable
  indexed choice selection and cancel/retry semantics remain unverified.
- Lab 16 East has a refused step not explained by the collision model.
  Remembered edges and rerouting pass it; retain the uncertainty.
- The forward Arris rat has no verified chase. The route crosses south
  and catches the reverse rat (object 13). Chase rows replan every four
  frames, run on long legs, and confirm frequently nearby. A 24-frame
  target refresh failed at natural entry by stopping at stale positions.
- Solid NPCs can disconnect a route before an event moves them. Use a
  reachable `via` point to start the event; the planner then retries.
  After the Bike Key handoff, revisit the basement to reset the crowd's
  positions before resting and leaving Arris.
- Object dialogue can temporarily display an overworld during a
  cutscene. The Composer waits through it instead of planning toward a
  field NPC on the overworld.
- Mandatory boss rows disable automatic escape. The full-route ROM test
  caught Yakra's healing/menu recovery exceeding the enemy-HP stall timer;
  the narrow Yakra replay now passes and the full test guards that failure.
- Complete instrumentation of later menus, status effects, party changes
  and failure recovery as needed for future optimizations or M8 tooling.

## Completion contract

Start from a fresh power-on/new game and finish after the chosen Lavos
clear reaches credits. Default names; controller input only; read-only
RAM and ROM geometry allowed (Bronze / Clean). No New Game+, injected
inventory, warps, stat refills, or mid-run state restores. Practice pin
loads and the explorer's state restores remain explicitly separate from
continuous evidence. Keep raw maps, screenshots, reports and reference
clones game-local and ignored.
