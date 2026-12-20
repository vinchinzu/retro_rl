# Plan

## Completed (M7 Clean Bronze)

Full-game Clean Bronze clear from cold power-on (`retro.State.NONE`) through all 8 Robot Masters + Wily Stages 1–6 to `PRESENTED BY CAPCOM U.S.A.` (`recordings/mega_man_2_full_clean_power_on.npz`, 147,577 frames, 0 deaths, 0 RAM writes, 0 mid-run state loads, bit-exact dual-core verified).

Route (`nes/mega_man_2/scripts/solve_game.py`):
1. Boot → NORMAL → Stage Select (`00_boot`)
2. Metal Man → Wood Man → Air Man → Crash Man → Flash Man → Quick Man → Bubble Man → Heat Man (`01_metal`..`08_heat`)
3. Wily 1 (Mecha Dragon) → Wily 2 (Picopico-kun) → Wily 3 (Guts Tank) → Wily 4 (Boobeam Trap, exact 7-shot Crash Bomber + Item-1) → Wily 5 (8-Boss Rush + Wily Machine 2) → Wily 6 (Alien w/ Bubble Lead → Ending & Staff Credits) (`09_wily1`..`14_wily6`)

## Next (M8)

1. Render and encode the M8 audiovisual MP4 capture from `recordings/mega_man_2_full_clean_power_on.npz` (cold power-on, synced audio/video) and inspect key frames across stages and ending/credits.
2. Update `docs/manifests/mega_man_2.yaml` with `best_video` and promote maturity to `M8`.
