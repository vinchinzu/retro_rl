# World Map External References

These files are external reference material for Level 4 and Level 11
world-map work. They are not validated navigation datasets.

## Primary local reference

- Stable extracted copy:
  `maps/world_map_gilmok_4320x2160.png`
- Source page:
  `https://gamefaqs.gamespot.com/snes/588823-new-horizons/map/17310-world-map`
- Author: Gilmok
- GameFAQs page date: 2022-03-21

The saved webpage bundle includes the exact map image from the requested page.
The extracted PNG is 4320x2160 and should be treated as the primary local
detail layer for manual world-map work.

## Original requested reference

- GameFAQs map page:
  `https://gamefaqs.gamespot.com/snes/588823-new-horizons/map/17310-world-map`
- Author: Gilmok
- GameFAQs page date: 2022-03-21
- The saved local webpage in `docs/` avoids the live-site fetch problem and is
  now the canonical provenance bundle for this reference.

## Alternate local detail asset

- Raw asset:
  `maps/world_map_fatratknight_2160x1080.png`
- Source page:
  `https://gamefaqs.gamespot.com/boards/588823-new-horizons/69973495`
- Source author: FatRatKnight
- Board-linked image URL:
  `http://www.unchartedwatersnewhorizons.com/files/uwnhmap.png`

The GameFAQs board thread describes this alternate map as:

- 16 colors
- 2160x1080 pixels
- one pixel per in-game tile

## Intended use

- Visual comparison against `START` overlay minimap captures.
- Manual lookup while Level 11 world datasets are still being built.
- Cross-check only. Validate any port, discovery, or terrain coordinate
  against ROM tables, RAM observations, or replayable states before promoting
  it into `datasets/`.

## Derived rough datasets

- `datasets/world/ports_rough_gamefaqs.json`
- `datasets/world/ports_rough_gamefaqs.csv`
- `datasets/world/discoveries_rough_gamefaqs.json`
- `datasets/world/discoveries_rough_gamefaqs.csv`
- `datasets/world/all_markers_rough_gamefaqs.json`

These are extracted from the saved Gilmok GameFAQs page bundle, not from the
ROM. They preserve the embedded marker coordinates and add approximate 2160x1080
world-tile coordinates derived from the normalized marker positions.

The saved GameFAQs page exposes 98 discovery markers, while `PLAN.md` and
`UWNHRando` notes mention 99 discoveries. Treat the extracted files as the
rough map layer, not canonical world data.

## Notes from the source thread

- Black regions are unreachable by normal sailing routes.
- Large dots for ports, supply ports, and villages hide some local terrain
  detail.
- The thread states that only 50 of 98 villages exist at the start of a new
  game.
