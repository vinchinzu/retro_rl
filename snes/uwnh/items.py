"""ROM item catalog (IDs match the live inventory at ``0x819D``)."""

from __future__ import annotations

# Items the campaign handles by name.
RAPIER = 3
FLAMBERGE = 12
CLAYMORE = 14
HALF_PLATE = 18
PLATE_MAIL = 19
BALM = 42
AQUAMARINE_TIARA = 52
MAGIC_MURAMASA = 73
CRUSADERS_ARMOR = 75
ERROLS_PLATE = 78

ITEM_NAMES: dict[int, str] = {
    0: "Dagger", 1: "Short Sword", 2: "Long Sword", 3: "Rapier",
    4: "Epee", 5: "Estock", 6: "Short Saber", 7: "Scimitar",
    8: "Japanese Sword", 9: "Cutlass", 10: "Broad Sword",
    11: "Blue Crescent", 12: "Flamberge", 13: "Basterd Sword",
    14: "Claymore", 15: "Saber",
    16: "Leather Armor", 17: "Chain Mail Armor", 18: "Half Plate",
    19: "Plate Mail Armor",
    20: "Quadrant", 21: "Sextant", 22: "Theodolite",
    23: "Pocket Watch", 24: "Telescope",
    25: "Cat", 26: "Golden Dragon", 27: "Telescope",
    29: "Letter of Marque (P)", 30: "Letter of Marque (S)",
    31: "Letter of Marque (O)", 32: "Letter of Marque (E)",
    33: "Letter of Marque (I)", 34: "Letter of Marque (H)",
    35: "Tax-Free Permit (P)", 36: "Tax-Free Permit (S)",
    37: "Tax-Free Permit (O)", 38: "Tax-Free Permit (E)",
    39: "Tax-Free Permit (I)", 40: "Tax-Free Permit (H)",
    41: "Rat Poison", 42: "Balm", 43: "Lime Juice",
    44: "Royal Crown",
    50: "Silk Shawl", 51: "China Dress", 52: "Aquamarine Tiara",
    53: "Platinum Comb", 54: "Ermine Coat", 55: "Circlet",
    56: "Peacock Fan", 57: "Silk Scarf", 58: "Velvet Coat",
    59: "Diamond Crown", 60: "Mermaid's Bracelet", 61: "Ruby Scepter",
    62: "Brass Candleholder", 63: "Jade Jewelbox",
    64: "Crown of Majesty", 65: "Gold Bracelet", 66: "Sapphire Ring",
    67: "Malachite Box", 68: "Garnet Brooch", 69: "Ruby Ring",
    73: "Magic Muramasa", 74: "Rune Blade",
    75: "Crusader's Armor", 76: "Crusader's Sword",
    77: "Siva's Magic Sword", 78: "Errol's Plate",
    80: "Map of Gold Mask", 81: "Map of Jade Table",
    82: "Map of Statue", 83: "Map of Lithograph",
    84: "Map of Crystal", 85: "Map of Pot of Fire",
    86: "Map of Sword", 87: "Map of Medallion",
    88: "Map of Staff", 89: "Old Map",
    90: "Gold Mask", 91: "Jade Table",
    92: "Statue With Eyes", 93: "Obsidian Lithograph",
    94: "Crystal of Darkness", 95: "Pot of Fire",
    96: "Sword of Destiny", 97: "Gold Medallion",
    98: "Staff of Poseidon", 99: "Treasure Chest",
}

WEAPON_IDS = range(0, 16)
ARMOR_IDS = range(16, 20)
NAV_TOOL_IDS = range(20, 25)
CONSUMABLE_IDS = (41, 42, 43)
GIFT_IDS = range(50, 70)
MAP_IDS = range(80, 90)
TREASURE_IDS = range(90, 100)


def item_name(item_id: int) -> str:
    """Look up an item name by ID, returning '???(id)' for unknown IDs."""
    return ITEM_NAMES.get(item_id, f"???({item_id})")
