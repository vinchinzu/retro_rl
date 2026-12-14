# Status: Final Fight

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Full Clean 1CC power-on → Belger defeat → ending & full credits MP4 |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

## Verified

- **Full Clean 1-Credit Clear (1CC) from cold power-on (`retro.State.NONE`)**:
  - `0` state loads, `0` RAM writes, `0` continues used.
  - Character: **Cody**, using Final Fight SNES's built-in Option Mode (`L+START` on title screen: `DIFFICULTY..a=01`, `DIFFICULTY..b=01`, `PLAYER=09`).
  - Final score at Belger defeat: **1,528,480** (`hp=54`, `lives=2` remaining).
  - Total frames: **158,725** (`44m 05.4s` @ 60 fps): `149,725` gameplay frames from cold power-on to Belger defeat (`boss_dead=1`) + `9,000` ending/credits frames capturing Jessica's rescue cutscene, the complete staff credits roll, `END`, and the post-END high-score initials screen.
  - Bit-exact `stable-retro` cold power-on replay verified (`fastcore` with `skip_dsp=False` matches `stable-retro` WRAM bit-for-bit across the entire campaign).
- **Verified cold power-on stage milestones (all natural transitions, zero bridges)**:
  - Stage 1 Slum + Damnd defeat (`boss_dead=1` at frame `12,961`, natural Subway entry at frame `13,681`, `rounds_cleared=1`, `lives=9`).
  - Stage 2 Subway + Sodom defeat (natural Break Car entry at frame `34,081`, `rounds_cleared=2`, `lives=9`).
  - Bonus 1 Break Car (natural West Side entry, `rounds_cleared=3`).
  - Stage 3 West Side + Double Andore Cage + Edi.E defeat (`boss_dead=1` at frame `53,761`, natural Bay Area entry at frame `54,301`, `rounds_cleared=4`, `lives=8`).
  - Stage 4 Bay Area + Abigail defeat (`boss_dead=1` at frame `91,681`, natural Break Glass entry at frame `92,161`, `rounds_cleared=5`, `lives=3`).
  - Bonus 2 Break Glass (natural Up Town entry at frame `94,021`, `rounds_cleared=6`, `lives=3`).
  - Stage 5 Up Town (Lobby → Elevator → Penthouse Hallway → Penthouse Roof) + **Belger defeat** (`boss_dead=1` at frame `149,725`, `hp=54`, `lives=2`) → ending & full credits (`rounds_cleared=7`, `game_status=0x0C` → `0x10`).
- **Artifacts** (gitignored under `snes/final_fight/recordings/`):
  - Video: `snes/final_fight/recordings/final_fight_clean_full_clear.mp4` (`263.42 MB`, H.264 `512x480` @ 60 fps + AAC stereo 32 kHz, input footer).
  - Tape: `snes/final_fight/recordings/final_fight_clean_full_clear.npz` (SHA-256 `e495d76a464f16fc69795b73777d0dc7dfde42ff545b086aaabfda9efb58eb38`).
  - Manifest: `snes/final_fight/recordings/final_fight_clean_full_clear.json`.
- **Root-cause WRAM fixes enabling natural boss/wave clears**:
  - Entity HP at `+0x14` is **signed 16-bit (`<h`)**, and `hp == 0` is still alive (`hp < 0` is dead). Previously reading only 1 byte misread Damnd/Sodom/Andore HP > 255 as "underflow ghosts".
  - Enemy slots have uniform stride `0xA0` (`0x1000`, `0x10A0`, `0x1140`, Boss `0x11E0`); Enemy 1 is `0x10A0`, not `0x10B0`.
- Existing unit test suite (`uv run pytest snes/final_fight/tests -q`): `91 passed`.

## Not done

- Normal-difficulty (`DIFFICULTY..a=04`, `DIFFICULTY..b=02`, default 3 lives) / Silver runtime policy optimization (M8 Clean campaign finish is already complete).
