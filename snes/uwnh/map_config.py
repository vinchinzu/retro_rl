"""Port coordinates and world-map data extracted from the UWNH ROM.

Port (x, y) coordinates use the same coordinate system as the RAM fields
``world_x`` (0x81BB u16_le) and ``world_y`` (0x81BD u16_le).  Extracted
via ``UWNHRando.getPortXY()`` from the headered US ROM.
"""

from __future__ import annotations

# (rom_index, name, x, y)
PORT_TABLE: list[tuple[int, str, int, int]] = [
    (0, "Lisbon", 120, 358),
    (1, "Seville", 142, 372),
    (2, "Istanbul", 352, 344),
    (3, "Barcelona", 194, 342),
    (4, "Algiers", 200, 376),
    (5, "Tunis", 242, 372),
    (6, "Valencia", 178, 356),
    (7, "Marseille", 212, 326),
    (8, "Genoa", 230, 320),
    (9, "Pisa", 240, 328),
    (10, "Naples", 260, 348),
    (11, "Syracuse", 270, 376),
    (12, "Palma", 196, 358),
    (13, "Venice", 258, 318),
    (14, "Ragusa", 288, 338),
    (15, "Candia", 330, 386),
    (16, "Athens", 324, 366),
    (17, "Salonika", 316, 344),
    (18, "Alexandria", 358, 416),
    (19, "Jaffa", 390, 410),
    (20, "Beirut", 392, 402),
    (21, "Nicosia", 378, 386),
    (22, "Tripoli", 258, 406),
    (23, "Kaffa", 386, 316),
    (24, "Azov", 410, 302),
    (25, "Trebizond", 418, 344),
    (26, "Ceuta", 144, 384),
    (27, "Bordeaux", 170, 314),
    (28, "Nantes", 166, 296),
    (29, "London", 180, 262),
    (30, "Bristol", 160, 264),
    (31, "Dublin", 136, 252),
    (32, "Antwerp", 214, 258),
    (33, "Amsterdam", 216, 248),
    (34, "Copenhagen", 254, 230),
    (35, "Hamburg", 240, 244),
    (36, "Oslo", 242, 190),
    (37, "Stockholm", 294, 196),
    (38, "Lubeck", 244, 242),
    (39, "Danzig", 288, 240),
    (40, "Riga", 322, 218),
    (41, "Bergen", 210, 192),
    (42, "Caracas", 1904, 588),
    (43, "Cartegena", 1852, 592),
    (44, "Havana", 1816, 502),
    (45, "Margarita", 1922, 584),
    (46, "Panama", 1828, 600),
    (47, "Porto Velho", 1826, 596),
    (48, "Santo Domingo", 1894, 540),
    (49, "Veracruz", 1736, 532),
    (50, "Jamaica", 1848, 542),
    (51, "Guatemala", 1768, 564),
    (52, "Pernambuco", 2064, 722),
    (53, "Rio de Janeiro", 2034, 824),
    (54, "Maracaibo", 1874, 590),
    (55, "Santiago", 1852, 526),
    (56, "Cayenne", 1996, 642),
    (57, "Madeira", 74, 402),
    (58, "Santa Cruz", 74, 438),
    (59, "San Jorge", 162, 596),
    (60, "Bissau", 76, 546),
    (61, "Luanda", 254, 704),
    (62, "Argin", 70, 494),
    (63, "Bathurst", 72, 538),
    (64, "Timbuktu", 154, 530),
    (65, "Abidjan", 148, 594),
    (66, "Sofala", 388, 762),
    (67, "Malindi", 418, 662),
    (68, "Mogadishu", 454, 614),
    (69, "Mombasa", 414, 670),
    (70, "Mozambique", 420, 734),
    (71, "Quelimane", 400, 748),
    (72, "Aden", 458, 540),
    (73, "Hormuz", 520, 450),
    (74, "Massawa", 426, 528),
    (75, "Cairo", 376, 428),
    (76, "Basra", 470, 426),
    (77, "Mecca", 416, 488),
    (78, "Quatar", 496, 458),
    (79, "Shiraz", 502, 450),
    (80, "Muscat", 532, 464),
    (81, "Diu", 576, 458),
    (82, "Cochin", 632, 562),
    (83, "Ceylon", 660, 576),
    (84, "Amboa", 934, 652),
    (85, "Goa", 622, 536),
    (86, "Malacca", 786, 606),
    (87, "Ternate", 934, 622),
    (88, "Banda", 948, 660),
    (89, "Dili", 934, 684),
    (90, "Pasei", 760, 604),
    (91, "Sunda", 820, 666),
    (92, "Calicut", 628, 552),
    (93, "Bankao", 810, 628),
    (94, "Zeiton", 894, 454),
    (95, "Macao", 862, 474),
    (96, "Hanoi", 812, 482),
    (97, "Changan", 840, 388),
    (98, "Sakai", 996, 390),
    (99, "Nagasaki", 956, 402),
]

PORT_BY_INDEX: dict[int, tuple[str, int, int]] = {
    idx: (name, x, y) for idx, name, x, y in PORT_TABLE
}

PORT_BY_NAME: dict[str, tuple[int, int, int]] = {
    name.lower(): (idx, x, y) for idx, name, x, y in PORT_TABLE
}


def nearest_port(x: int, y: int, limit: int = 5) -> list[tuple[int, str, float]]:
    """Return up to *limit* ports sorted by distance to (x, y)."""
    results: list[tuple[float, int, str]] = []
    for idx, name, px, py in PORT_TABLE:
        dx = min(abs(x - px), 2048 - abs(x - px))  # world wraps at x=2048
        dy = abs(y - py)
        dist = (dx * dx + dy * dy) ** 0.5
        results.append((dist, idx, name))
    results.sort()
    return [(idx, name, dist) for dist, idx, name in results[:limit]]
