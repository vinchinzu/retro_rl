# Sea Zone Currents — ROM Tables

**Date:** 2026-04-15  
**Source:** ROM analysis + RAM discovery log  
**Dataset:** `sea_zone_currents.json` (this directory)

---

## Summary

The UWNH game stores sea zone environmental data (wind/current patterns + weather events) in three 30×15-cell ROM tables. Each cell byte encodes:

| Bits | Field | Encoding |
|------|-------|----------|
| 7–6 | Weather event | `00`=none, `01`=storm, `10`=wind-stop, `11`=fog |
| 5–3 | **Direction zone** | 0–7, likely 8 compass directions (convention TBD) |
| 2–0 | Sub-zone | Unknown (possibly wind force tier or sub-region) |

---

## ROM Table Locations

| Table | File Offset (w/ 512B header) | Size | Label |
|-------|------------------------------|------|-------|
| T1 | `0xF3900` = 997632 | 450 bytes | Spring/Summer seasonal |
| T2 | `0xF3AC2` = 998082 | 450 bytes | Fall/Winter seasonal |
| T3 | `0xF3C84` = 998532 | 450 bytes | Omni/Always year-round |

Grid layout: 30 columns × 15 rows = 450 cells.

---

## Direction Zone Grids (mid-3-bits, 0–7)

### T1 — Spring/Summer

```
     col: 0         1         2
          0123456789012345678901234567890 (approx)
row  0:  555555444455554444111111111111
row  1:  155550444455555500111111151111
row  2:  111534400055555777011111111111
row  3:  111333335555550770012311011111
row  4:  144444444455577666663311111111
row  5:  444443355650077766661222011111
row  6:  444443331150077755552323011111
row  7:  411421111111007666664443065555
row  8:  400000111111111555554444055555
row  9:  000000777777777777770000077777
row 10:  000007777777777777777777770777
row 11:  000007777777777007777777000777
row 12:  332225443221071111115400000770
row 13:  222222222222222222222332213444
row 14:  222222222222222222222222223332
```

### T2 — Fall/Winter

```
row  0:  541111111111111222333343414444
row  1:  511111111111111124444432331545
row  2:  511111111155511155545513333345
row  3:  111111444445554322211444333041
row  4:  114411444455533322211144333221
row  5:  444445555555333222111144432211
row  6:  555555555555555555555555555555
row  7:  555555555555555555555555555555
row  8:  555555555533355555555555555555
row  9:  500115533333144555557700005555
row 10:  001055577771155666667700775567
row 11:  770006777700006666667770005567
row 12:  221122222201005655555555004552
row 13:  222222222222222222224432215321
row 14:  222222222222222222222222242222
```

**Season diff:** 305/450 cells change between T1 and T2 — consistent with monsoon reversal.

---

## Weather Events (top 2 bits) — Same for T1 and T2

```
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . W . . . . . . . . . . . . . . W . . . . . . . . . . .
. . . W W . . . . . . . . . . . . . W . . . . . W W . . . .
S W W . W . . . . . . . . . . . . . . . . . . . W W . . . .
. . . . . . . . . . . . . . W . . . . . . . . . . . W W . .
. . . . . . . . . . . . . W W . . . . . . . . . . . . . . .
. . . . . . . . . . . . . W W . . . W W . . . . . W F . . .
W W . . . . . . . . . . . F W . . . W W . . . . . W W . . .
W W W . . . . . W W . . . . . . . . . . . . . . . . . . . .
. . . . . . . . W W . . . . . . . . . . . . . . . . . . . .
W W . . . . . . W W . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
(rows 12–14 all clear)
```

`S`=storm, `W`=wind-stop, `F`=fog, `.`=clear

---

## Ocean Basin RAM Values

When sailing, WRAM `0x7E4E37` (zone_A) and `0x7E4E39` (zone_B) hold:

| Basin | zone_A (0x4E37) | zone_B (0x4E39) | Known states |
|-------|----------------|----------------|--------------|
| Atlantic + East Med | 154 | 46 | Near_Lisbon, Bay_of_Biscay, Sailed_North, Sail_Egypt |
| West Med + Brazil | 96 | 88 | sail_to_genoa, sail_to_athens, brazil |
| Indian Ocean | 212 | 70 | east_africa |

The values {96, 154, 212} are evenly spaced (+58 each), suggesting they may be computed (e.g., `base + zone_id * 58`) rather than read from a direct ROM table. The corresponding ROM lookup table was not found as a simple structure.

---

## Per-Ship Nav Angle (WRAM 0x7E4E35)

Zone-fixed, all 8 states distinct. Encodes the **resultant wind+current heading** for the flagship (per-hull: escort values differ in same zone).

| State | wind_dir° | nav_angle (raw) | nav_angle° |
|-------|-----------|-----------------|-----------|
| Near_Lisbon | 242 | 209 | 293.9° |
| Bay_of_Biscay | 291 | 112 | 157.5° |
| Sailed_North_Full | 160 | 126 | 177.2° |
| Sail_Egypt | 88 | 185 | 260.2° |
| sail_to_genoa | 332 | 110 | 154.7° |
| sail_to_athens | 258 | 96 | 135.0° |
| brazil | 352 | 88 | 123.8° |
| east_africa | 212 | 70 | 98.4° |

---

## Open Questions

1. **Direction convention:** What compass bearing does each of 0–7 in the dir_zone field represent? Likely `N=0,NE=1,...,NW=7` or `E=0,NE=1,...` — needs calibration via known-zone sailing.
2. **Sub-zone (bits 2–0):** Possibly wind force tier, sub-region ID, or base frequency — not yet decoded.
3. **T3 role:** The "Omni" table has a different dir_zone pattern from T1/T2. May encode base current direction (year-round component) that overlays with the seasonal T1/T2 values.
4. **Zone_37/zone_39 ROM source:** The 3-value encoding for ocean basins is set at zone-entry from ROM. Not found as a standalone table; likely computed in SNES code from a position-indexed zone ID table using a small per-basin parameter block.
5. **Grid geographic anchor:** World-map ship coordinates (WRAM `0x7E81BB`, `0x7E81BD`) not yet confirmed — true absolute positions unknown, so grid rows/cols can't be tied to lat/lon.
