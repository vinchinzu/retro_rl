# Plan — Zelda II (NES)

## Goal

Advance from M3 (isolated segments verified) toward a verified Clean continuous clear of Zelda II: The Adventure of Link.

## Next milestones

1. **M4 natural-entry** — chain cold power-on (`retro.State.NONE`) → file select →
   North Palace exit → West Hyrule road → Town of Rauru → Shield spell
   (`$077B == 1`) with zero state loads and zero RAM writes.
2. **M5 chained suffix** — exit Rauru Wise Man house & town → cross Parapa Cave
   (dark side-scroll combat) → enter Parapa Palace (Palace 1).
3. **Palace 1 (Parapa)** — map enemy/boss HP slots (`$00C2..$00C7`), collect
   Candle (`$0785`), defeat Horsehead, place Crystal 1 (`$0794: 6 → 5`).
4. **M6–M8 campaign** — Palaces 2–6, required spells/items, Great Palace
   (Thunderbird + Dark Link corner crouch-stab), continuous dry run + capture.

## Bottleneck

Natural-entry M4 verification from cold power-on through North Palace exit and Rauru Shield spell, followed by Parapa Cave / Palace 1 side-scroll combat.

## Notes

- Platform: NES (fceumm via `stable-retro` custom integration `ZeldaII-Nes`).
- Shared ROM root: `roms/Nintendo/NES/`.
- Research dossier & RAM provenance: [dossier.md](dossier.md), [ram_map.md](ram_map.md).
