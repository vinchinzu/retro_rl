# Plan — Mike Tyson's Punch-Out!! (NES)

## Goal

Achieved **M8** (verified Clean cold power-on → all 14 bouts through Mike Tyson → World Champion Ending & Staff Credits `14-0 14KO / THE END`, with deterministic replay verification and MP4 + manifest + `.npz` tape capture).

## Optional future improvements

1. **Speed optimization**: tighten bout beam search (e.g. Round 1 TKOs on Great Tiger, Piston Honda 2, Soda Popinski, Bald Bull 2, Don Flamenco 2, Mr. Sandman, and Mike Tyson) to compress total run duration below 20 minutes.
2. **Closed-loop reactive policy (Silver/Gold)**: distill per-opponent telegraph/counter patterns into a live zero-search reactive policy that clears the 14-bout circuit in real time.

## Notes

- Platform is NES `fceumm` (`PunchOut-Nes`). Shared ROM zip is `roms/Nintendo/NES/Mike Tyson's Punch-Out!!.zip`.
- Full-game solver: `nes/punch_out/solver.py` and `nes/punch_out/scripts/solve_circuit.py`.
- Cold power-on determinism verifier & M8 MP4 encoder: `nes/punch_out/scripts/verify_full_run.py`.
