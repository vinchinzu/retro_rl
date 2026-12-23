"""Seed corpus manifest, ALTTPR spoiler parser, and legacy fixture schema."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from alttp_rando.paths import (
    CORPUS_DIR,
    DEMO_SEED_DIR,
    MANIFEST_PATH,
    REPO_ROOT,
    SEEDS_DIR,
    TEST_SEED_DIR,
    TEST_SEED_NUMBER,
)

DEFAULT_SETTINGS: dict[str, str] = {
    "logic": "noglitches",
    "goal": "ganon",
    "mode": "standard",
    "accessibility": "items",
}

# Region/dungeon top-level keys present in official ALTTPR v31 spoiler logs.
_SPOILER_LOCATION_SECTIONS: tuple[str, ...] = (
    "Hyrule Castle",
    "Eastern Palace",
    "Desert Palace",
    "Tower Of Hera",
    "Tower of Hera",
    "Castle Tower",
    "Agahnims Tower",
    "Dark Palace",
    "Palace of Darkness",
    "Swamp Palace",
    "Skull Woods",
    "Thieves Town",
    "Thieves' Town",
    "Ice Palace",
    "Misery Mire",
    "Turtle Rock",
    "Ganons Tower",
    "Ganon's Tower",
    "Light World",
    "Death Mountain",
    "Dark World",
    "Caves",
    "Special",
)

_PRIZE_SUFFIX = " - Prize"
_MEDALLION_KEYS: tuple[str, ...] = (
    "Turtle Rock Medallion",
    "Misery Mire Medallion",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "_", text)
    return text.strip("_") or "seed"


def _strip_player_suffix(text: str) -> str:
    """Strip ALTTPR multiworld player suffix (e.g. ``'Link's House:1'`` -> ``'Link's House'``)."""
    s = str(text).strip()
    if re.search(r":\d+$", s):
        return s.rsplit(":", 1)[0]
    return s


# ---------------------------------------------------------------------------
# Multi-seed patched ALTTPR corpus manifest & spoiler parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedEntry:
    """One patched ALTTPR seed in the multi-seed corpus."""

    idx: int
    seed_id: str
    seed_hash: str
    rom_path: Path
    spoiler_path: Path | None = None
    state_path: Path | None = None
    mode: str = "open"
    goal: str = "ganon"
    weapons: str = "randomized"
    rom_sha256: str = ""
    seed_url: str = ""
    settings: dict[str, Any] = field(default_factory=dict)

    def to_manifest_dict(self, *, relative_to: Path = REPO_ROOT) -> dict[str, Any]:
        def _rel(p: Path | None) -> str | None:
            if p is None:
                return None
            try:
                return str(p.resolve().relative_to(relative_to.resolve()))
            except ValueError:
                return str(p)

        return {
            "idx": self.idx,
            "seed_id": self.seed_id,
            "seed_hash": self.seed_hash,
            "seed_url": self.seed_url,
            "mode": self.mode,
            "goal": self.goal,
            "weapons": self.weapons,
            "rom_path": _rel(self.rom_path),
            "spoiler_path": _rel(self.spoiler_path),
            "state_path": _rel(self.state_path),
            "rom_sha256": self.rom_sha256,
            "settings": dict(self.settings),
        }


@dataclass(frozen=True)
class SpoilerData:
    """Parsed ALTTPR spoiler log (locations, playthrough spheres, prizes, medallions)."""

    locations: dict[str, str]
    playthrough: dict[str, dict[str, str]]
    spheres: list[dict[str, str]]
    prizes: dict[str, str]
    medallions: dict[str, str]
    settings: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)
    region_locations: dict[str, dict[str, str]] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _extract_spoiler_root(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap ``{'spoiler': {...}}`` if given a full ALTTPR API response dict."""
    if isinstance(raw.get("spoiler"), Mapping):
        return raw["spoiler"]
    return raw


def parse_spoiler(spoiler_path: Path | str | Mapping[str, Any]) -> SpoilerData:
    """Parse an ALTTPR ``spoiler.json`` file (or pre-loaded dict) into :class:`SpoilerData`."""
    if isinstance(spoiler_path, Mapping):
        raw_top = dict(spoiler_path)
    else:
        raw_top = json.loads(Path(spoiler_path).read_text(encoding="utf-8"))
        if not isinstance(raw_top, dict):
            raise ValueError(f"Expected JSON object in spoiler: {spoiler_path}")

    sp = _extract_spoiler_root(raw_top)
    meta = dict(sp.get("meta") or {})
    settings = {
        "mode": meta.get("mode", meta.get("world_state", "open")),
        "goal": meta.get("goal", "ganon"),
        "weapons": meta.get("weapons", "randomized"),
        "logic": meta.get("logic", "NoGlitches"),
        "accessibility": meta.get("accessibility", "items"),
        "item_placement": meta.get("item_placement", "basic"),
        "dungeon_items": meta.get("dungeon_items", "standard"),
        "entry_crystals_tower": meta.get("entry_crystals_tower", "7"),
        "entry_crystals_ganon": meta.get("entry_crystals_ganon", "7"),
        **{
            k: v
            for k, v in meta.items()
            if k not in ("build", "name", "world_id", "worlds")
        },
    }

    locations: dict[str, str] = {}
    region_locations: dict[str, dict[str, str]] = {}
    prizes: dict[str, str] = {}
    medallions: dict[str, str] = {}

    # Accept explicit Prizes section (pyz3r formatted spoiler) if present.
    raw_prizes = sp.get("Prizes")
    if isinstance(raw_prizes, Mapping):
        for dungeon, prize in raw_prizes.items():
            prizes[str(dungeon)] = _strip_player_suffix(str(prize))

    for section in _SPOILER_LOCATION_SECTIONS:
        block = sp.get(section)
        if not isinstance(block, Mapping):
            continue
        sec_clean: dict[str, str] = {}
        for raw_loc, raw_item in block.items():
            if not isinstance(raw_item, (str, int, float)):
                continue
            loc = _strip_player_suffix(str(raw_loc))
            item = _strip_player_suffix(str(raw_item))
            if loc in _MEDALLION_KEYS or (section == "Special" and "Medallion" in loc):
                medallions[loc] = item
                continue
            if section == "Special" and loc in (
                "DiggingGameDigs",
                "Waterfall Bottle",
                "Pyramid Bottle",
            ):
                continue
            if loc.endswith(_PRIZE_SUFFIX):
                dungeon_name = loc[: -len(_PRIZE_SUFFIX)]
                prizes[dungeon_name] = item
                continue
            locations[loc] = item
            sec_clean[loc] = item
        if sec_clean:
            region_locations[section] = sec_clean

    # Parse playthrough spheres (sorted numerically: "0", "1", "2", ...).
    playthrough: dict[str, dict[str, str]] = {}
    spheres: list[dict[str, str]] = []
    raw_pt = sp.get("playthrough")
    if isinstance(raw_pt, Mapping):
        def _sphere_sort_key(k: str) -> tuple[int, int | str]:
            try:
                return (0, int(k))
            except ValueError:
                return (1, str(k))

        for sphere_key in sorted(raw_pt.keys(), key=_sphere_sort_key):
            entry = raw_pt[sphere_key]
            if not isinstance(entry, Mapping):
                continue
            flat: dict[str, str] = {}
            for k, v in entry.items():
                if isinstance(v, Mapping):
                    for raw_loc, raw_item in v.items():
                        flat[_strip_player_suffix(str(raw_loc))] = _strip_player_suffix(
                            str(raw_item)
                        )
                elif isinstance(v, (str, int, float)):
                    flat[_strip_player_suffix(str(k))] = _strip_player_suffix(str(v))
            playthrough[str(sphere_key)] = flat
            if str(sphere_key).isdigit():
                spheres.append(flat)

    return SpoilerData(
        locations=locations,
        playthrough=playthrough,
        spheres=spheres,
        prizes=prizes,
        medallions=medallions,
        settings=settings,
        meta=meta,
        region_locations=region_locations,
        raw=dict(sp),
    )


def parse_seed_spec(spec: str) -> list[int]:
    """Parse comma-separated indices and inclusive ranges (e.g. ``'1,2,4-5'``)."""
    indices: list[int] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"invalid seed range: {part!r}")
            indices.extend(range(lo, hi + 1))
        else:
            indices.append(int(part))
    return list(dict.fromkeys(indices))


def _resolve_corpus_path(raw: str | Path, *, base_dir: Path | None = None) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    if base_dir is not None and (base_dir / path).exists():
        return (base_dir / path).resolve()
    return (REPO_ROOT / path).resolve()


def _detect_boot_state(rom_path: Path) -> Path | None:
    for name in ("boot_first_play.state", "FirstPlay.state"):
        candidate = rom_path.parent / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_manifest(manifest_path: Path | str = MANIFEST_PATH) -> list[SeedEntry]:
    """Load all :class:`SeedEntry` records from ``roms/alttp_rando/manifest.json``."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(
            f"ALTTPR corpus manifest not found at {mpath}; "
            "run `uv run python -m alttp_rando.scripts.fetch_seeds` or pass --rom."
        )
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {mpath}")

    entries: list[SeedEntry] = []
    for item in raw:
        idx = int(item["idx"])
        rom_path = _resolve_corpus_path(item["rom_path"], base_dir=mpath.parent)
        raw_spoiler = item.get("spoiler_path")
        spoiler_path: Path | None
        if raw_spoiler:
            spoiler_path = _resolve_corpus_path(raw_spoiler, base_dir=mpath.parent)
        else:
            cand = rom_path.parent / "spoiler.json"
            spoiler_path = cand.resolve() if cand.is_file() else None
        raw_state = item.get("state_path")
        state_path: Path | None
        if raw_state:
            resolved_state = _resolve_corpus_path(raw_state, base_dir=mpath.parent)
            state_path = resolved_state if resolved_state.is_file() else None
        else:
            state_path = _detect_boot_state(rom_path)

        entries.append(
            SeedEntry(
                idx=idx,
                seed_id=str(item.get("seed_id") or f"seed_{idx}"),
                seed_hash=str(item.get("seed_hash") or item.get("hash") or ""),
                rom_path=rom_path,
                spoiler_path=spoiler_path,
                state_path=state_path,
                mode=str(item.get("mode", "open")),
                goal=str(item.get("goal", "ganon")),
                weapons=str(item.get("weapons", "randomized")),
                rom_sha256=str(item.get("rom_sha256", "")),
                seed_url=str(item.get("seed_url", "")),
                settings=dict(item.get("settings") or {}),
            )
        )
    return entries


def save_manifest(
    entries: Sequence[SeedEntry],
    manifest_path: Path | str = MANIFEST_PATH,
    *,
    relative_to: Path = REPO_ROOT,
) -> Path:
    """Write ``manifest.json`` sorted by ``idx``."""
    mpath = Path(manifest_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda e: e.idx)
    payload = [e.to_manifest_dict(relative_to=relative_to) for e in ordered]
    mpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return mpath


def discover_seeds(
    manifest_path: Path | str = MANIFEST_PATH,
    seed_spec: str | None = None,
    roms: Sequence[Path | str] | None = None,
) -> list[SeedEntry]:
    """Discover ALTTPR seeds from explicit ``roms`` or ``manifest.json``."""
    if roms:
        out: list[SeedEntry] = []
        seen_ids: set[str] = set()
        for i, raw_rom in enumerate(roms, start=1):
            rom_path = _resolve_corpus_path(raw_rom)
            seed_id = (
                rom_path.parent.name
                if rom_path.parent.name.startswith("seed_")
                else rom_path.stem
            )
            if seed_id in seen_ids:
                seed_id = f"{seed_id}_{i}"
            seen_ids.add(seed_id)
            spoiler = rom_path.parent / "spoiler.json"
            mode = "open"
            goal = "ganon"
            weapons = "randomized"
            seed_hash = ""
            settings: dict[str, Any] = {}
            if spoiler.is_file():
                try:
                    sp = parse_spoiler(spoiler)
                    mode = str(sp.settings.get("mode", mode))
                    goal = str(sp.settings.get("goal", goal))
                    weapons = str(sp.settings.get("weapons", weapons))
                    settings = dict(sp.settings)
                except Exception:
                    pass
            seed_data_path = rom_path.parent / "seed_data.json"
            if seed_data_path.is_file():
                try:
                    sd = json.loads(seed_data_path.read_text(encoding="utf-8"))
                    seed_hash = str(sd.get("hash", seed_hash))
                except Exception:
                    pass
            out.append(
                SeedEntry(
                    idx=i,
                    seed_id=seed_id,
                    seed_hash=seed_hash,
                    rom_path=rom_path,
                    spoiler_path=spoiler.resolve() if spoiler.is_file() else None,
                    state_path=_detect_boot_state(rom_path),
                    mode=mode,
                    goal=goal,
                    weapons=weapons,
                    settings=settings,
                )
            )
        return out

    all_entries = load_manifest(manifest_path)
    if not seed_spec:
        return sorted(all_entries, key=lambda e: e.idx)

    wanted = parse_seed_spec(seed_spec)
    by_idx = {e.idx: e for e in all_entries}
    missing = [idx for idx in wanted if idx not in by_idx]
    if missing:
        raise ValueError(f"Seed indices not found in {manifest_path}: {missing}")
    return [by_idx[idx] for idx in wanted]


# ---------------------------------------------------------------------------
# Legacy offline fixture SeedPackage API (kept backward-compatible)
# ---------------------------------------------------------------------------


@dataclass
class SeedPackage:
    name: str
    directory: Path
    seed_number: str
    settings: dict[str, str] = field(default_factory=dict)
    spoiler: list[Any] = field(default_factory=list)
    locations: list[dict[str, Any]] = field(default_factory=list)
    patch_path: str | None = None
    rom_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    source: str = "fixture"

    @property
    def meta_path(self) -> Path:
        return self.directory / "meta.json"

    @property
    def spoiler_path(self) -> Path:
        return self.directory / "spoiler.json"

    @property
    def locations_path(self) -> Path:
        return self.directory / "locations.json"

    def write(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": self.name,
            "seed_number": self.seed_number,
            "settings": self.settings,
            "location_count": len(self.locations),
            "spoiler_entries": len(self.spoiler),
            "patch_path": self.patch_path,
            "rom_path": self.rom_path,
            "source": self.source,
            "created_at": self.meta.get("created_at", _utc_now()),
            **{k: v for k, v in self.meta.items() if k != "created_at"},
        }
        self.meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        self.spoiler_path.write_text(
            json.dumps(self.spoiler, indent=2) + "\n", encoding="utf-8"
        )
        self.locations_path.write_text(
            json.dumps(self.locations, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path | str) -> SeedPackage:
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        spoiler_path = directory / "spoiler.json"
        locations_path = directory / "locations.json"
        spoiler = (
            json.loads(spoiler_path.read_text(encoding="utf-8"))
            if spoiler_path.is_file()
            else []
        )
        locations = (
            json.loads(locations_path.read_text(encoding="utf-8"))
            if locations_path.is_file()
            else []
        )
        return cls(
            name=str(meta.get("name", directory.name)),
            directory=directory,
            seed_number=str(meta.get("seed_number", "")),
            settings=dict(meta.get("settings") or {}),
            spoiler=spoiler,
            locations=locations,
            patch_path=meta.get("patch_path"),
            rom_path=meta.get("rom_path"),
            meta={
                k: v
                for k, v in meta.items()
                if k
                not in {
                    "name",
                    "seed_number",
                    "settings",
                    "location_count",
                    "spoiler_entries",
                    "patch_path",
                    "rom_path",
                    "source",
                }
            },
            source=str(meta.get("source", "fixture")),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["directory"] = str(self.directory)
        return data


def write_fixture_seed(
    *,
    seed_number: str = TEST_SEED_NUMBER,
    name: str | None = None,
    settings: Mapping[str, str] | None = None,
    directory: Path | None = None,
) -> SeedPackage:
    name = name or f"fixture_{_slugify(seed_number)}"
    directory = directory or (SEEDS_DIR / name)
    locations = [
        {"location": "Link's Uncle", "item": "Progressive Sword", "region": "Hyrule Castle"},
        {"location": "Secret Passage", "item": "Lamp", "region": "Hyrule Castle"},
        {"location": "Sanctuary", "item": "Heart Container", "region": "Light World"},
        {"location": "Eastern Palace - Big Chest", "item": "Bow", "region": "Eastern Palace"},
    ]
    spoiler = [{"Sphere 0": {locations[0]["location"]: locations[0]["item"]}}]
    pkg = SeedPackage(
        name=name,
        directory=directory,
        seed_number=str(seed_number),
        settings={**DEFAULT_SETTINGS, **dict(settings or {})},
        spoiler=spoiler,
        locations=locations,
        meta={"created_at": _utc_now(), "note": "offline fixture for logic graph"},
        source="fixture",
    )
    pkg.write()
    return pkg


def ensure_test_seed() -> SeedPackage:
    if (TEST_SEED_DIR / "meta.json").is_file():
        return SeedPackage.load(TEST_SEED_DIR)
    return write_fixture_seed(
        seed_number=TEST_SEED_NUMBER, name="test_seed", directory=TEST_SEED_DIR
    )


def ensure_demo_seed() -> SeedPackage:
    """JP vanilla FirstPlay demo package (no rando patch yet)."""
    if (DEMO_SEED_DIR / "meta.json").is_file():
        return SeedPackage.load(DEMO_SEED_DIR)
    pkg = write_fixture_seed(
        seed_number="demo",
        name="demo_seed",
        directory=DEMO_SEED_DIR,
        settings={
            "logic": "noglitches",
            "goal": "ganon",
            "mode": "standard",
            "accessibility": "items",
            "rom": "jp_1.0",
        },
    )
    meta = json.loads(pkg.meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "note": "JP vanilla FirstPlay demo (no rando patch yet)",
            "rom_variant": "japanese_1.0",
            "rom_path": "roms/zelda3_jp.sfc",
            "start_state": "FirstPlay",
            "integration": "ALTTPRando-Snes",
            "xxh32": "0x8AC8FD15",
            "source": "demo_fixture",
        }
    )
    pkg.meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return SeedPackage.load(DEMO_SEED_DIR)


__all__ = [
    "CORPUS_DIR",
    "DEFAULT_SETTINGS",
    "MANIFEST_PATH",
    "SeedEntry",
    "SeedPackage",
    "SpoilerData",
    "discover_seeds",
    "ensure_demo_seed",
    "ensure_test_seed",
    "load_manifest",
    "parse_seed_spec",
    "parse_spoiler",
    "save_manifest",
    "write_fixture_seed",
]
