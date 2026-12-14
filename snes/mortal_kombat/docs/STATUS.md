# Status: Mortal Kombat (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Maturity | M8 |
| Best verified result | Clean cold power-on Liu Kang arcade clear through Shang Tsung, Liu Kang ending, and full staff/cast credits (MP4 + manifest + `.npz` tape) |
| Runtime class | Bronze |
| Intervention class | Clean |
| Last verification | 2026-12-13 |

## Verified

- **Full cold power-on arcade clear (`M8`, Clean, Bronze)**:
  - Single pure controller-input tape (`70,875` frames / `19m 41.25s` at 60 fps),
    replayed from cold power-on (`retro.State.NONE`, `0` state loads, `0` RAM
    writes, `0` continues) in `stable-retro` with native 32 kHz audio.
  - Verified artifacts under `snes/mortal_kombat/recordings/`:
    - Video: `snes/mortal_kombat/recordings/mortal_kombat_full_arcade_clean.mp4` (`512x480`, 60 fps, H.264 + AAC, 144.21 MiB)
    - Manifest: `snes/mortal_kombat/recordings/mortal_kombat_full_arcade_clean.json`
    - Tape: `snes/mortal_kombat/recordings/mortal_kombat_full_arcade_clean.npz`
  - Replay command:
    `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/mortal_kombat/scripts/replay_full_arcade.py --from-npz snes/mortal_kombat/recordings/mortal_kombat_full_arcade_clean.npz --no-video`
- **Match-by-match splits (Liu Kang, score `5,463,500` at Shang Tsung KO, `30` P1 KOs, `2` P2 KOs, `16` Flawless KOs)**:
  - Match 1 (`m=0`): Johnny Cage — 2-0 (KOs at `5,351`, `7,139` Flawless; transition `7,863`)
  - Match 2 (`m=1`): Sonya — 2-0 (KOs at `10,050`, `12,195` Flawless; transition `12,918`)
  - Match 3 (`m=2`): Sub-Zero — 2-0 (KOs at `15,214`, `17,361`; transition `18,077`)
  - Match 4 (`m=3`): Raiden — 2-1 (KOs at `21,433`, P2 `22,931`, `24,753`; transition `25,164`)
  - Match 5 (`m=4`): Kano — 2-0 (KOs at `27,465`, `29,356`; transition `29,783`)
  - Match 6 (`m=5`): Johnny Cage — 2-1 (KOs at `32,177`, P2 `34,074`, `36,034`; transition `36,752`)
  - Match 7 (`m=6`): Liu Kang mirror — 2-0 (KOs at `38,912`, `40,787`; transition `41,503`)
  - Endurance 1 (`m=7`, Courtyard): Kano & Raiden — 2-0, **Double Flawless** (4/4 KOs at `161/0`: `42,826`, `43,442`, `44,575`, `45,127`)
  - Endurance 2 (`m=8`, Warrior Shrine): Sub-Zero & Sonya — 2-0, **Double Flawless** (4/4 KOs at `161/0`: `48,169`, `48,790`, `49,909`, `50,676`)
  - Endurance 3 (`m=9`, Goro's Lair): Raiden & Sub-Zero — 2-0 (4/4 KOs: `52,721` `161/0`, `53,240` `161/0`, `54,410` `136/0`, `54,851` `136/0`)
  - Sub-Boss (`m=9`, `p2=7`, Goro's Lair): Goro — 2-0, **Double Flawless** (KOs at `56,881` `161/0`, `58,494` `161/0`)
  - Final Boss (`m=10`, `p2=8`, Goro's Lair): Shang Tsung — 2-0, **Double Flawless** (KOs at `61,160` `161/0`, `62,375` `161/0`)
  - Post-boss ending & credits (`62,375..70,875`): "YOU HAVE DEFEATED SHANG TSUNG !!" (`63,875`), Liu Kang ending (`65,375`), full staff & cast credits (`67,175..70,475`) through fade-out (`70,775`).
- **Offline generation & parity note**:
  - Frames `0..41,503` reuse the verified model-free `NATURAL_THROUGH_FIGHT7_RLE` prefix.
  - Frames `41,503..62,375` were discovered offline via 4-worker `retro_harness.fastcore` (`skip_dsp=False`) facing-relative combat beam search (`scripts/solve_arcade_tail.py`), then replayed with 0 state loads and 0 RAM writes from cold power-on in `stable-retro`.
  - Note: MK1's SPC reads DSP output registers (`dsp_reads > 0`), so `skip_dsp=False` is mandatory for bit-exact `fastcore` ↔ `stable-retro` parity.
- Health max is `161`. Liu Kang id is `3`. RAM addresses are in `docs/ram_map.md`.

## Not done

- A reactive (non-tape) real-time policy clearing the full 12-match arcade ladder from power-on.
- Speedrun optimization (setting difficulty to Very Easy / tightening Match 1–7 splits and Test Your Might / menu timing).
