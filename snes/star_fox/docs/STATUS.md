# Status — Star Fox completion run

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on (`retro.State.NONE`) Route 1 full clear -> Andross defeat -> Stage 1–6 tally & rolling credits (`165,708` frames, 46m 01.8s, 0 state loads, 0 RAM writes) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

## Verified M8 Capture

- **Manifest**: `snes/star_fox/recordings/star_fox_route1_poweron_clean.json`
- **Video**: `snes/star_fox/recordings/star_fox_route1_poweron_clean.mp4` (`256x224`, 60 fps, H.264, `165,708` frames, 96 MB)
- **Controller tape**: `snes/star_fox/recordings/star_fox_route1_poweron_clean.npz` (`sha256`: `ac0a1b6ba04f5e8f...`)
- **Final WRAM SHA-256**: `4fd1c26214bb63d305eb029e162b163a627af0c432ceefc5fff75cea3cea0ea4`
- **Final Frame SHA-256**: `661a7d29b34993dd090ccf58afd99d5fc564945db6b1bff1da1e423b1109bf04`
- **Replay contract**: `retro.State.NONE` cold power-on in `stable-retro` (Snes9x Super FX), `state_loads=0`, `ram_writes=0`.
- **Stage 1–6 clear tally** (verified visually at frame `162,108`):
  - Stage 1 — Corneria (Attack Carrier): `76%` (clear frame `20,264`, 0 deaths)
  - Stage 2 — Asteroid (Rock Crusher): `67%` (clear frame `50,975`, 0 deaths)
  - Stage 3 — Space Armada (Atomic Base): `67%` (clear frame `87,310`, 0 deaths)
  - Stage 4 — Meteor (Dancing Insector): `67%` (clear frame `111,978`, 0 deaths)
  - Stage 5 — Venom Orbit (Phantron): `89%` (clear frame `126,461`, 0 deaths)
  - Stage 6 — Venom Surface (Phantron Walker) & Andross Base (Andross Face + Cube Brain): `48%` (Andross defeated frame `156,707`, ending with `lives=2`, 1 strategic checkpoint respawn at Andross Base entrance for full 40 HP + 3 Nova Bombs)
- **Ending & Credits**: Squadron reunion (`f=159,408`), Stage 1–6 clear tally (`f=162,108`), and boss cast credits roll (`f=164,508` Attack Carrier, `f=165,708` Rock Crusher) verified visually under `snes/star_fox/recordings/route1_screens/`.

## Reproduction

```bash
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/star_fox/scripts/verify_route1_poweron.py
```

## Technical notes

- Verified Rev 2 WRAM map and boss weak-point addresses are documented in `snes/star_fox/docs/ram_map.md`.
- `stable-retro` Snes9x Super FX is bit-exact deterministic across cold power-on and `get_state`/`set_state`; `FastEnv` diverges on Super FX (`dsp_read_count > 11000`), so all solving and verification run on `stable-retro`.
- Fixed broken absolute ROM symlink at `custom_integrations/StarFox-Snes/rom.sfc` to relative `../../roms/Star Fox.smc` (USA Rev 2, SHA-1 `cf08148cd8f26d51f8c67c956179dfc594e7a4f1`).
