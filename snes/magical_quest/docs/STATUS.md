# Status — The Magical Quest Starring Mickey Mouse

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean full-game completion from cold power-on to credits / THE END (108 segments, 95,195 frames, MP4 verified) |
| Last verification | 2026-12-20 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M8 complete — Clean cold power-on full-game completion + MP4 video** |
| Integration | `MagicalQuest-Snes` |
| ROM SHA-1 | `30e75cf0749a99e88f6c710b44c1b36f0ec0f4a5` |
| Difficulty | EASY (selected cleanly via in-game OPTIONS menu) |

## Done

- Cold power-on (`retro.State.NONE`, `use_restricted_actions=retro.Actions.ALL`, 0 state loads, 0 RAM writes) full-game completion across all 6 stages (S1–S6) in **108 chained segments** / **95,195 frames** (1,586.58 s / 26.44 min at 60 fps).
- Stage 6-3 skips both optional mini-boss rooms from `95b_s6_3_up_top` by pushing the green bouncing block (`0x0940`) left with Firefighter water, climbing the upper shaft (`96_s6_3_on_367` -> `97b_s6_3_to_pete` -> `98b_s6_3_climb_up`), and entering the Stage 6-4 boss door (`99c_s6_4_left_door`).
- Final boss Emperor Pete (`0x07B0`, HP byte `0x07C1` starting at `180`) defeated cleanly at frame **85,195** (`hp=2/5`, `magic=2`, `water=17`, `lives=2`) using a Firefighter water phase (`180 → 142`, `100b_s6_4_pete_ff`), zero-damage swap to Magician (`101m_s6_4_pete_mag_ready`), and Magician finishing phase (`142 → 255` underflow, `102m2_s6_4_pete_WIN`).
- Full ending sequence verified visually from `stable-retro` cold power-on screenshots:
  - [`recordings/m8_pete_defeat.png`](../recordings/m8_pete_defeat.png) (frame 85,195 — Emperor Pete defeat blow)
  - [`recordings/m8_pluto_rescued.png`](../recordings/m8_pluto_rescued.png) (frame 85,795 — Pluto rescued)
  - [`recordings/m8_donald_cutscene.png`](../recordings/m8_donald_cutscene.png) (frame 87,595 — Mickey wakes up / Donald cutscene)
  - [`recordings/m8_credits.png`](../recordings/m8_credits.png) (frame 91,195 — rolling credits)
  - [`recordings/m8_the_end.png`](../recordings/m8_the_end.png) (frame 95,195 — `THE END`)
- Bit-exact **131,072/131,072 WRAM parity** between `fastcore` and cold power-on `stable-retro`, plus **2 independent cold power-on `stable-retro` determinism passes**:
  - Final WRAM SHA-256: `1e84ae22f8e5594c0797d756ad5df40794a4448e094e23b7804b57fbb6360e4b`
  - Action tape SHA-256: `6e313fc371f25b9898d88d08a829b8f74ce0eefeb29c11f21e216f6b6a1d0cd6`
- Artifacts written under `snes/magical_quest/recordings/`:
  - [`recordings/magical_quest_clean_m8.mp4`](../recordings/magical_quest_clean_m8.mp4) (H.264 512×480 @ 60 fps + AAC, 1,586.58 s, 217,724,423 bytes)
  - [`recordings/magical_quest_clean_m8.npz`](../recordings/magical_quest_clean_m8.npz)
  - [`recordings/magical_quest_clean_m8.json`](../recordings/magical_quest_clean_m8.json)

## Remaining / Optional polish

- Clean up the milestone heuristic in `verify_m7.py` (guard `ending_credits_start` with `f_num > boss_defeat_frame`).
- Optional future work: Normal/Hard difficulty runs or segment-time optimization.

## Verify

```bash
uv run python snes/magical_quest/verify_m7.py --reuse-mp4
QT_QPA_PLATFORM=offscreen uv run pytest snes/magical_quest/tests -q
```
