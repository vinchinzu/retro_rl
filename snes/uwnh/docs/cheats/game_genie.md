# UWNH Cheat Notes

Web cheat sources checked on 2026-04-04:

- Almar's Guides: `https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/GameGenie/`
- Almar's Guides PAR index: `https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/ProActionReplay/`
- Almar's Guides unlimited water: `https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/proactionreplay/UnlimitedWater/`
- Almar's Guides unlimited food: `https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/proactionreplay/UnlimitedFood/`
- Almar's Guides speed codes: `https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/proactionreplay/Speedy/`
- GameHacking.org: `https://gamehacking.org/game/45288`

Runtime note:

- `stable-retro` exposes `env.em.add_cheat(str)` and accepts Game Genie strings.
- `stable-retro` also accepts the PAR-style raw codes used below, such as
  `7E201B80`.
- The internet gold codes below do affect runtime in this harness, but not cleanly
  enough to use as deterministic test fixtures. From `QuickSave_Seville`, the
  claimed `65535 gold` pair only raised the confirmed `gold` field to `255`, and
  the claimed `9999 gold` pair only raised it to `231`.
- For repo-local testing and state publication, use direct save-state RAM patching
  instead of relying on emulator-side cheat injection.

## CLI Dev Flags

Named presets are available through `uwnh_bot.py` and `run_bot.sh`:

```bash
./run_bot.sh list-cheats

./run_bot.sh play --state WorldMap_Near_Lisbon --cheat sea-dev
./run_bot.sh play --state WorldMap_Near_Lisbon --cheat sea-dev-max
./run_bot.sh capture-state --from-state WorldMap_Near_Lisbon --save TmpSea \
  --cheat sea-dev
```

Verified local sea-navigation presets:

| Preset | Meaning | Verified local effect |
| --- | --- | --- |
| `sea-dev` | `no-storms` + `no-scurvy` + flagship food/water freeze | Pins `7E201B=0x80`, `7E415E=0x00`, `7E661A=0x7F`, `7E661C=0x7F` on `WorldMap_Near_Lisbon` |
| `sea-dev-max` | `sea-dev` + flagship speed boost | Also pins `7E41EB=0xFF` |
| `sea-dev-fleet` | `no-storms` + `no-scurvy` + food/water freeze for ships `S1-S17` | Configured from PAR fleet code pages; start-state local verification currently covers `S1` |

## Gold

| Goal | Device | Codes | Local status |
| --- | --- | --- | --- |
| `65535` gold | Game Genie | `EE4E-927B`, `EE4E-925B` | Injects, but did not yield deterministic `65535` in this harness |
| `9999` gold | Game Genie | `354E-927B`, `D74E-925B` | Injects, but did not yield deterministic `9999` in this harness |

Local deterministic equivalent:

- Raw WRAM gold address in the Snes9x `RAM` block is `0x25F3` as `u16_be`.
- Usable cash for bank-facing UI also depends on the overlapping 24-bit
  little-endian value at `0x25F4`.
- For `65535` usable cash, patch both fields:
  - `0x25F3` as `u16_be` -> `65535`
  - `0x25F4` as `u24` -> `65535`
- This offset was derived locally by matching the raw save-state RAM block across
  `QuickSave_Seville`, `Start_Working`, `Market_Seville_PriceList`,
  `Market_Seville_AfterFishBuy`, and `Market_Seville_SellQuantity`.
- Example deterministic patch:

```bash
uv run python scripts/patch_state.py \
  --source-state Lisbon_Dock_0600 \
  --output-state Lisbon_Dock_0600_HighGold \
  --set-u16-be 0x25F3=65535 \
  --set-u24 0x25F4=65535
```

## Shipyard-Relevant Codes

| Goal | Device | Codes | Status |
| --- | --- | --- | --- |
| Always have `50,000` gold invested in Antwerp shipyard | Game Genie | `9D6B-2E56`, `A76B-2E86` | Not yet tested locally |
| New ships ready immediately | Game Genie | `DD09-7744`, `EE09-7714`, `BF09-77C4`, `DA09-7734` | Not yet tested locally |
| Ships take `0` days to build | Game Genie | `DD4B-773F` | Not yet tested locally |
| Ship load capacity becomes `32524` cargo | Game Genie | `CBD0-7F47`, `5ED0-7FC7`, `3CD0-7F37` | Not yet tested locally |
| View ship stats to get `255` guns and a speedy ship | Game Genie | `CBDD-8DB1`, `EEDD-8FF1`, `BFDD-84F1` | Not yet tested locally |
| Carronade available in store | Game Genie | `D575-871F`, `6775-873F`, `F176-8D4F` | Not yet tested locally |

## Economy / Supply Codes

| Goal | Device | Codes | Status |
| --- | --- | --- | --- |
| Trade goods cost `0` | Game Genie | `CE49-77EB` | Not yet tested locally |
| Item shop items cost `0` | Game Genie | `CE22-EDFA` | Not yet tested locally |
| Ship supply costs `0` | Game Genie | `CEB8-84D8` | Not yet tested locally |
| Donate `1` gold for nearly max gold | Game Genie | `267E-5410` | Not yet tested locally |

## Sea Navigation Codes

| Goal | Device | Codes | Local status |
| --- | --- | --- | --- |
| No storms | PAR | `7E201B80` | Verified on `WorldMap_Near_Lisbon`; pins `7E201B` to `0x80` |
| No scurvy / one DAS | PAR | `7E415E00` | Verified on `WorldMap_Near_Lisbon`; pins `7E415E` to `0x00` |
| Unlimited flagship water | PAR | `7E661A7F` | Verified on `WorldMap_Near_Lisbon`; pins `7E661A` to `0x7F` |
| Unlimited flagship food | PAR | `7E661C7F` | Verified on `WorldMap_Near_Lisbon`; pins `7E661C` to `0x7F` |
| Unlimited water at sea | Game Genie | `C955-7471` | Verified to alter live supply bytes on `WorldMap_Near_Lisbon` |
| Unlimited food at sea | Game Genie | `C958-5751` | Verified to alter live supply bytes on `WorldMap_Near_Lisbon` |
| Flagship speedy | PAR | `7E41EBFF` | Verified on `WorldMap_Near_Lisbon`; pins `7E41EB` to `0xFF` |
