# Status — Pilotwings

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on Normal campaign clear (Lessons 1–4 + Helicopter Rescue → Silver Pilot's Wings `No. 400718`, `0x009E == 4`) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **full campaign verified (M8)** |
| Integration | `Pilotwings-Snes` |
| ROM zip | `Pilotwings.zip` |
| Video | [pilotwings_campaign_clean.mp4](../recordings/pilotwings_campaign_clean.mp4) |
| Manifest | [pilotwings_campaign_clean.json](../recordings/pilotwings_campaign_clean.json) |
| Tape | [pilotwings_campaign_clean.npz](../recordings/pilotwings_campaign_clean.npz) |

## Verified Clean Power-On Campaign (2026-12-13)

Replayed blind from cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) in `stable-retro` (DSP-1 enabled) across **88,221 frames (24:30.350 @ 60 fps)** — H.264 `512x480` @ 60 fps + AAC `32 kHz` stereo (`453 MiB`), matching `fastcore` (`skip_dsp=True`) on all 12 milestone frames.

| Lesson / Mission | Events & Scores | Total / Pass | Clear Frame | Milestone Screenshot |
|------------------|-----------------|--------------|-------------|----------------------|
| Lesson 1 (A Class) | Light Plane `79`, Skydiving `50` | **129 / 120** | `10,405` | [milestone_a_license.png](../recordings/milestone_a_license.png) (`No. 985206`) |
| Lesson 2 (B Class) | Light Plane `64`, Skydiving `89`, Rocketbelt `100` | **253 / 220** | `23,885` | [milestone_b_license.png](../recordings/milestone_b_license.png) (`No. 394391`) |
| Lesson 3 (Silver) | Light Plane `69`, Rocketbelt `90`, Hang Glider `85` | **244 / 230** | `45,924` | [milestone_silver_license.png](../recordings/milestone_silver_license.png) (`No. 520771`) |
| Lesson 4 (Final) | Light Plane `72`, Skydiving `72`, Rocketbelt `90`, Hang Glider `80` | **314 / 300** | `74,386` | Helicopter Rescue unlocked (`0x0CAB == 4`) |
| Helicopter Rescue | Carrier takeoff → East/NE AA flank → `beam_search` helipad touchdown `(4287, 1665, 0)` (1.4 units from `(4288, 1664)`, `0x0097 == 0`) | **Cleared** | `85,376` | [milestone_heli_rescue.png](../recordings/milestone_heli_rescue.png) |
| Ending | Rescue cutscene → **Silver Pilot's Wings** (`No. 400718`, `0x009E == 4`, Expert Mode unlocked) | **Ending verified** | `87,501` | [ending_silver_wings.png](../recordings/ending_silver_wings.png) |

- Tape SHA-256: `393dbfc68acc04992bcd4f2a90472a65b2d66fbbdf2deacb077845352b91e9f1`
- Final `stable-retro` WRAM SHA-256: `d180d16c96a0c36807774b8f8f53d8dc6f54c3cc4d50378ea89e8a938db7a0b2`

## Done

- DSP-1 / `fastcore` parity verified: `SnesFastFactory(rom, skip_dsp=True)` matches `stable-retro` on 131,069 / 131,072 WRAM bytes on cold boot (3 SPC700 audio ring bytes only) and 100% of gameplay WRAM milestones across all 88,221 frames.
- Full WRAM map documented in [ram_map.md](ram_map.md) and decoded in [ram.py](../ram.py) (kinematics, lesson/aircraft/timer/target/crash flags, BCD scores, dynamic 3D object pool `0x1274..0x1700`).
- Closed-loop controllers for all 5 vehicles (Light Plane, Skydiving, Rocketbelt, Hang Glider, Helicopter) + parallel `race_trials` and `beam_search` (`jobs=4`) in [campaign.py](../campaign.py).
- End-to-end Clean cold power-on solver, `stable-retro` verifier, and H.264+AAC MP4 recorder in [record_campaign.py](../scripts/record_campaign.py).
- Unit tests in [test_ram.py](../tests/test_ram.py).

## Not done

- Expert Mode campaign (Lessons 5–8 + Helicopter Rescue 2 → Gold Pilot's Wings & full staff credits).

## Next

Optional stretch goal: extend [campaign.py](../campaign.py) with Expert Mode (Lessons 5–8 + Helicopter 2 → Gold Pilot's Wings).
