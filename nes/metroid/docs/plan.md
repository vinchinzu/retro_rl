# Plan — Metroid (NES)

## Completed (M7 Clean Cold Power-On)

1. **Full Any% Cold Power-On Solver (`scripts/solve_game.py` + `solver.py`)**:
   - Chains **164 verified pure-controller segments** (`143,944` frames, `39m 59s`, 0 RAM writes, 0 mid-run state loads) from cold power-on (`retro.State.NONE`) to the Mission Complete / Ending screen.
   - Full route: Boot → Morph Ball → First Missiles → Bombs → Energy Tank #1 → Kraid's Lair (Kraid Defeated) → Long Beam → Ice Beam → Norfair (High Jump Boots) → Ridley's Lair (Ridley Defeated) → Brinstar HP/Missile Farm → Tourian Bridge → Tourian Entry & Metroid Hallways → 5 Zebetites → Mother Brain Defeated → Escape Shaft `(1,11) -> (1,3)` → Escape Elevator → Ending (`GREAT !! YOU FULFILED YOUR MISSION.`).
2. **Verification & Artifacts**:
   - `nes/metroid/recordings/metroid_full_clean_power_on.npz` + `.json` + `ending_credits.png` finalized via `retro_harness.nes_campaign.finalize_nes_m7`.
   - Bit-exact dual-core parity confirmed between `stable-retro` and `retro_harness.fastcore.nes`.

## Next (M8)

- Encode M8 audiovisual capture (MP4/WebM with synced NES audio + video) from `nes/metroid/recordings/metroid_full_clean_power_on.npz`.

## Key Engineering Notes

- Cart WRAM (`$6000–$7FFF`) is mapped at `0x0800..0x27FF` in `env.read_ram()` (`$6878` equipment, `$6879` missiles, `$687A` cap, `$687B`/`$687C` Kraid/Ridley flags, `$6883` game beaten).
- Door transitions require holding the walking direction (`L` or `R`) until `in_door == 0` in the target cell; standing flush against a blue door can clip Samus's arm cannon past the bubble (step back ~18f before firing).
- Use `dedup_scope="layer"` in `beam_search` for doors, farming, Zebetites, and Mother Brain so timed waiting/firing states on the same tile are not prematurely collapsed across steps; use `dedup_scope="global"` on enemy-free vertical shaft climbs (such as the Escape Shaft).
- Always close any open libretro `make_nes_env` before calling `dump_stall_png` or `finalize_nes_m7` (single-instance libretro guard).
