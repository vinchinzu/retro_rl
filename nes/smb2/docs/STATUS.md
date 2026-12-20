# Status — Super Mario Bros. 2 (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Continuous Clean cold power-on Any% warp-route clear (1-1 → 1-2 → 1-3 [W4] → 4-1 → 4-2 [W6] → 6-1 → 6-2 → 6-3 → 7-1 → 7-2 → Wart → full Cast Roll & "The End"), 56,461 frames (941.02s), 0 deaths |
| Last verification | 2026-12-18 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Integration | `SuperMarioBros2-Nes` |
| ROM zip | `roms/Nintendo/NES/Super Mario Bros. 2.zip` |
| Manifest | [smb2_full_clean_power_on.json](../recordings/smb2_full_clean_power_on.json) |
| Tape | `nes/smb2/recordings/smb2_full_clean_power_on.npz` (`(56461, 9)` int8) |
| Ending capture | [ending_credits.png](../recordings/ending_credits.png) |
| Tape SHA-256 | `f548e61bd5e50b253b9992eef91b66525cdb5948e3b1532700fd89afcbc6a73d` |
| Final RAM SHA-256 | `c8e4e02c7eba908418ddf468c92738f3922a519f372e01a45f9e69825af90de6` |

## Verification summary

- **Synthesized by our own solver** (`nes/smb2/solver.py` + `NesFastFactory` / `fceumm_fast_libretro.so` + hardware `dedup_addrs` across 41 chained segments, 100% Princess Toadstool). No TASVideos inputs are used.
- **Cold power-on replay (`retro.State.NONE`, 0 RAM writes, 0 mid-run loads)**:
  `uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/smb2/recordings/smb2_full_clean_power_on.npz`
  → `OK smb2_full_clean_power_on.npz: 56461 frames, RAM c8e4e02c7eba9084 on stable-retro (15 s), same on the fast core (3 s); manifest agrees`.
- **Ending verification**: `GameMilestoneCounter` (`$06F3`) transitions `1 -> 2` (`ContributorScene`: "CONTRIBUTOR PRINCESS 0 0 0 8", frame 46,966) → `3` (`MarioSleepingScene`: Mario dreaming, waking up, full Cast Roll, and `"The End"`, frame 48,672 → 56,461), `MusicPlaying2 == 4`, `BossBeaten == 44`, `CurrentLevel == 19` (7-2), `deaths == 0`, `final_lives == 3`, `final_hp == 2`.

## Stage splits

| Split | Frame | Time (s) |
|-------|------:|---------:|
| 1-1 start (cold power-on → Princess control) | 390 | 6.50 |
| 1-1 clear → 1-2 | 5,193 | 86.55 |
| 1-2 clear (Pidgit cliff-skip) → 1-3 | 9,122 | 152.03 |
| 1-3 Subspace Warp Jar → 4-1 | 10,795 | 179.92 |
| 4-1 clear (Rocket + Ice Sprint) → 4-2 | 14,380 | 239.67 |
| 4-2 Subspace Warp Jar → 6-1 | 17,252 | 287.53 |
| 6-1 clear (Key jar + Green Birdo) → 6-2 | 21,425 | 357.08 |
| 6-2 clear (Albatosses + Birdo) → 6-3 | 25,711 | 428.52 |
| 6-3 clear (Quicksand shortcut + Tryclyde) → 7-1 | 30,452 | 507.53 |
| 7-1 clear (Albatoss Rocket + Spark tower) → 7-2 | 36,327 | 605.45 |
| 7-2 Wart defeated (6 veggies, 0 damage) | 45,782 | 763.03 |
| Full Cast Roll & "The End" | 56,461 | 941.02 |

## Not done

- M8: encode audiovisual capture (`.mp4`) and upload/final verification.
