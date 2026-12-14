"""Named dev-cheat presets for UWNH manual play and capture flows."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


_RAW_CHEAT_RE = re.compile(r"^[0-9A-Fa-f:-]+$")

_SOURCE_GG = "https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/GameGenie/"
_SOURCE_PAR = "https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/ProActionReplay/"
_SOURCE_PAR_WATER = "https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/proactionreplay/UnlimitedWater/"
_SOURCE_PAR_FOOD = "https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/proactionreplay/UnlimitedFood/"
_SOURCE_PAR_SPEED = "https://almarsguides.com/retro/walkthroughs/snes/games/UnchartedWatersNewHorizons/proactionreplay/Speedy/"


@dataclass(frozen=True)
class CheatPreset:
    name: str
    description: str
    codes: tuple[str, ...]
    source_url: str | None = None
    notes: tuple[str, ...] = ()


_FLEET_WATER_CODES = (
    "7E661A7F",
    "7E66387F",
    "7E66567F",
    "7E66747F",
    "7E66927F",
    "7E66B07F",
    "7E66CE7F",
    "7E66EC7F",
    "7E670A7F",
    "7E67287F",
    "7E67467F",
    "7E67647F",
    "7E67827F",
    "7E67A07F",
    "7E67BE7F",
    "7E67DC7F",
    "7E67FA7F",
)

_FLEET_FOOD_CODES = (
    "7E661C7F",
    "7E663A7F",
    "7E66587F",
    "7E66767F",
    "7E66947F",
    "7E66B27F",
    "7E66D07F",
    "7E66EE7F",
    "7E670C7F",
    "7E672A7F",
    "7E67487F",
    "7E67667F",
    "7E67847F",
    "7E67A27F",
    "7E67C07F",
    "7E67D77F",
    "7E67FC7F",
)

_FLEET_SPEEDY_CODES = (
    "7E41EBFF",
    "7E41F4FF",
    "7E41FDFF",
    "7E4206FF",
    "7E420FFF",
    "7E4218FF",
    "7E4221FF",
    "7E422AFF",
    "7E4233FF",
    "7E423CFF",
    "7E4245FF",
    "7E424EFF",
    "7E4257FF",
    "7E4260FF",
    "7E4269FF",
)


_PRESETS: dict[str, CheatPreset] = {
    "no-storms": CheatPreset(
        name="no-storms",
        description="Disable storms at sea",
        codes=("7E201B80",),
        source_url=_SOURCE_PAR,
    ),
    "no-scurvy": CheatPreset(
        name="no-scurvy",
        description="Force one DAS and suppress scurvy drift",
        codes=("7E415E00",),
        source_url=_SOURCE_PAR,
    ),
    "flagship-water": CheatPreset(
        name="flagship-water",
        description="Freeze flagship water at 127",
        codes=("7E661A7F",),
        source_url=_SOURCE_PAR_WATER,
    ),
    "flagship-food": CheatPreset(
        name="flagship-food",
        description="Freeze flagship food at 127",
        codes=("7E661C7F",),
        source_url=_SOURCE_PAR_FOOD,
    ),
    "fleet-water": CheatPreset(
        name="fleet-water",
        description="Freeze water for ships S1-S17 at 127",
        codes=_FLEET_WATER_CODES,
        source_url=_SOURCE_PAR_WATER,
    ),
    "fleet-food": CheatPreset(
        name="fleet-food",
        description="Freeze food for ships S1-S17 at 127",
        codes=_FLEET_FOOD_CODES,
        source_url=_SOURCE_PAR_FOOD,
    ),
    "flagship-speedy": CheatPreset(
        name="flagship-speedy",
        description="Max out flagship speed",
        codes=("7E41EBFF",),
        source_url=_SOURCE_PAR_SPEED,
    ),
    "fleet-speedy": CheatPreset(
        name="fleet-speedy",
        description="Max out speed for ships S1-S15",
        codes=_FLEET_SPEEDY_CODES,
        source_url=_SOURCE_PAR_SPEED,
        notes=("Source page only lists S1-S15 speed codes.",),
    ),
    "free-supply-all": CheatPreset(
        name="free-supply-all",
        description='Make harbor "Supply All" free',
        codes=("CEB8-84D8",),
        source_url=_SOURCE_GG,
        notes=('Game Genie source notes this works when you choose "SUPPLY ALL".',),
    ),
}

_PRESETS["sea-dev"] = CheatPreset(
    name="sea-dev",
    description="Sea-navigation dev preset: no storms, no scurvy, flagship food/water freeze",
    codes=(
        *_PRESETS["no-storms"].codes,
        *_PRESETS["no-scurvy"].codes,
        *_PRESETS["flagship-water"].codes,
        *_PRESETS["flagship-food"].codes,
    ),
    notes=("Recommended minimal preset for Phase 4 sea navigation work.",),
)
_PRESETS["sea-dev-fleet"] = CheatPreset(
    name="sea-dev-fleet",
    description="Sea-navigation dev preset for multi-ship fleets",
    codes=(
        *_PRESETS["no-storms"].codes,
        *_PRESETS["no-scurvy"].codes,
        *_PRESETS["fleet-water"].codes,
        *_PRESETS["fleet-food"].codes,
    ),
)
_PRESETS["sea-dev-max"] = CheatPreset(
    name="sea-dev-max",
    description="Sea-navigation dev preset plus flagship speed boost",
    codes=(
        *_PRESETS["sea-dev"].codes,
        *_PRESETS["flagship-speedy"].codes,
    ),
)


def available_cheats() -> tuple[CheatPreset, ...]:
    return tuple(_PRESETS[name] for name in sorted(_PRESETS))


def resolve_cheat_specs(specs: Iterable[str]) -> tuple[CheatPreset, ...]:
    resolved: list[CheatPreset] = []
    for raw_spec in specs:
        spec = raw_spec.strip()
        if not spec:
            continue
        preset = _PRESETS.get(spec)
        if preset is not None:
            resolved.append(preset)
            continue
        if _RAW_CHEAT_RE.fullmatch(spec):
            resolved.append(
                CheatPreset(
                    name=f"raw:{spec}",
                    description="Raw emulator cheat code",
                    codes=(spec.upper(),),
                )
            )
            continue
        raise ValueError(f"Unknown cheat preset or raw code: {spec}")
    return tuple(resolved)


def apply_cheats(env, specs: Iterable[str]) -> tuple[CheatPreset, ...]:
    resolved = resolve_cheat_specs(specs)
    seen_codes: set[str] = set()
    for preset in resolved:
        for code in preset.codes:
            if code in seen_codes:
                continue
            env.em.add_cheat(code)
            seen_codes.add(code)
    return resolved


def cheat_hud_lines(applied: Iterable[CheatPreset]) -> list[str]:
    labels = [preset.name for preset in applied]
    if not labels:
        return []
    return [f"Cheats: {', '.join(labels)}"]


def cheat_listing_lines() -> list[str]:
    lines: list[str] = []
    for preset in available_cheats():
        lines.append(f"{preset.name}: {preset.description}")
        lines.append(f"  codes: {', '.join(preset.codes)}")
        if preset.source_url:
            lines.append(f"  source: {preset.source_url}")
        for note in preset.notes:
            lines.append(f"  note: {note}")
    return lines
