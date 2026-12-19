# Status — Super Mario Bros. 2 (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M1 |
| Best verified result | Power-on → controllable 1-1 at frame 304 |
| Last verification | 2026-12-18 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Integration | `SuperMarioBros2-Nes` |
| ROM zip | `roms/Nintendo/NES/Super Mario Bros. 2.zip` |
| Evidence | [level1_control_proof.json](../artifacts/evidence/level1_control_proof.json) |

The input is TASVideos #1724M, an FCEUX movie. On stable-retro it plays through
1-1 and reaches 1-2 at frame 2,974, then drifts and loses its lives. It is a route
reference, not a result.

## Not done

- A policy of our own for any level
- Enemy, door and item RAM
