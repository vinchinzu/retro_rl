# Plan — Pilotwings

Ladder #8 (tier 2). Normal Flight Club campaign (Lessons 1–4 + Helicopter Rescue → Silver Pilot's Wings `No. 400718`) is **M8 verified** from cold power-on (`retro.State.NONE`). See [STATUS.md](STATUS.md) and [ram_map.md](ram_map.md).

## Completed architecture

1. **RAM instrumentation (`ram.py`, `docs/ram_map.md`)**:
   - Kinematics (`0x0036` yaw, `0x003A` roll, `0x0048..0x004C` velocity, `0x0054..0x0058` position/altitude, `0x005A` throttle, `0x005C` pitch).
   - Mission state (`0x009E` lesson, `0x0CAB` aircraft, `0x0097` crash/shot flag, `0x0C19..0x0C1D` timer, `0x0CB0..0x0CB2` target pad, `0x1F80..0x1F89` BCD scores).
   - Dynamic 3D object pool (`0x1274..0x1700`, stride `0x26`) for rings, arches, thermals, and Rocketbelt orbs.
2. **All 5 vehicle policies + search (`campaign.py`)**:
   - Light Plane cascaded bank-to-turn PD + glide-slope runway landing.
   - Skydiving velocity-vector wind-canceling steering + `race_trials` jump/flare tuning.
   - Rocketbelt 2D linear velocity servo + target landing pad descent.
   - Hang Glider thermal climbing, dynamic double-pass ring navigation, and `race_trials` landing flare.
   - Helicopter carrier takeoff, East/NE AA flank corridor, and `beam_search` (`jobs=4`) AA-evading helipad touchdown.
3. **Cold power-on replay & MP4 capture (`scripts/record_campaign.py`)**:
   - Solves in `fastcore` (`skip_dsp=True`, `jobs=4`) and verifies blind from `retro.State.NONE` (0 state loads, 0 RAM writes) in `stable-retro`.

## Future stretch goals

- **Expert Mode (Lessons 5–8 + Helicopter Rescue 2 → Gold Pilot's Wings & credits)**:
  - Enter Expert Mode via password `400718` or continue seamlessly after Silver Pilot's Wings.
  - Tune wind/night/visibility margins for Lessons 5–8 and add AA/base navigation for Helicopter Mission 2.
- **Score optimization**:
  - Push bonus-stage triggers and higher lesson scores (e.g., 100-point landings on Light Plane and Hang Glider).
