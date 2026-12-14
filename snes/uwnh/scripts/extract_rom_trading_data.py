from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROM_PATH = (
    REPO_ROOT
    / "custom_integrations"
    / "UnchartedWatersNewHorizons-Snes"
    / "rom.sfc"
)
DEFAULT_TS_OUTPUT_PATH = (
    REPO_ROOT / "port" / "src" / "data" / "generated" / "romTradingData.ts"
)
DEFAULT_JSON_OUTPUT_PATH = (
    REPO_ROOT / "datasets" / "trading" / "rom_trade_model.json"
)

PORT_NAME_TABLE = 577879
PORT_RECORD_TABLE = 580761
PORT_RECORD_SIZE = 37
PORT_COUNT = 100

COMMODITY_NAME_TABLE = 725393
COMMODITY_COUNT = 46

MARKET_TABLE = 725925
MARKET_RECORD_SIZE = 128
MARKET_TYPE_COUNT = 13

COMMODITY_TEXT_SPACE_CODES = {0x44, 0x4D}


def rom_index(offset: int, header_size: int) -> int:
    return offset if header_size else offset - 512


def read_u8(blob: bytes, offset: int, *, header_size: int) -> int:
    return blob[rom_index(offset, header_size)]


def read_u16_le(blob: bytes, offset: int, *, header_size: int) -> int:
    start = rom_index(offset, header_size)
    return int.from_bytes(blob[start : start + 2], "little", signed=False)


def read_c_string(
    blob: bytes,
    offset: int,
    *,
    header_size: int,
    max_size: int,
) -> str:
    start = rom_index(offset, header_size)
    chunk = blob[start : start + max_size]
    end = chunk.find(b"\x00")
    if end == -1:
        end = len(chunk)
    return chunk[:end].decode("ascii")


def decode_commodity_name(raw: list[int]) -> str:
    out: list[int] = []
    i = 0
    while i < len(raw):
        byte = raw[i]
        if byte == 0x1B and i + 1 < len(raw):
            if raw[i + 1] in COMMODITY_TEXT_SPACE_CODES and out and out[-1] != 0x20:
                out.append(0x20)
            i += 2
            continue
        out.append(byte)
        i += 1
    return bytes(out).decode("latin1").strip()


def extract_commodity_names(blob: bytes, *, header_size: int) -> list[str]:
    names: list[str] = []
    current: list[int] = []
    cursor = rom_index(COMMODITY_NAME_TABLE, header_size)

    while len(names) < COMMODITY_COUNT:
        byte = blob[cursor]
        cursor += 1
        if byte == 0:
            names.append(decode_commodity_name(current))
            current = []
            continue
        current.append(byte)

    return names


def extract_market_types(blob: bytes, *, header_size: int) -> list[dict[str, Any]]:
    market_types: list[dict[str, Any]] = []

    for market_type_id in range(MARKET_TYPE_COUNT):
        market_offset = MARKET_TABLE + market_type_id * MARKET_RECORD_SIZE
        buy_back_prices = [
            read_u16_le(
                blob,
                market_offset + 2 * rom_good_id,
                header_size=header_size,
            )
            for rom_good_id in range(COMMODITY_COUNT)
        ]
        sale_prices = [
            read_u16_le(
                blob,
                market_offset + 92 + 2 * slot,
                header_size=header_size,
            )
            for slot in range(9)
        ]
        sold_good_rom_ids: list[int | None] = []
        industry_requirements: list[int | None] = []
        for slot in range(9):
            raw_good_id = read_u8(
                blob,
                market_offset + 110 + slot,
                header_size=header_size,
            )
            sold_good_rom_ids.append(None if raw_good_id == 0xFF else raw_good_id)

            raw_requirement = read_u8(
                blob,
                market_offset + 119 + slot,
                header_size=header_size,
            )
            industry_requirements.append(
                None if raw_requirement == 0xFF else raw_requirement * 10
            )

        market_types.append(
            {
                "marketTypeId": market_type_id,
                "buyBackPrices": buy_back_prices,
                "salePrices": sale_prices,
                "soldGoodRomIds": sold_good_rom_ids,
                "industryRequirements": industry_requirements,
            }
        )

    return market_types


def extract_ports(
    blob: bytes,
    commodity_names: list[str],
    *,
    header_size: int,
) -> list[dict[str, Any]]:
    ports: list[dict[str, Any]] = []

    for port_index in range(PORT_COUNT):
        record_offset = PORT_RECORD_TABLE + port_index * PORT_RECORD_SIZE
        specialty_raw = read_u8(blob, record_offset, header_size=header_size)
        specialty_good_rom_id = None if specialty_raw == 0xFF else specialty_raw

        port_name = read_c_string(
            blob,
            PORT_NAME_TABLE + 22 * port_index,
            header_size=header_size,
            max_size=16,
        )

        ports.append(
            {
                "portId": str(port_index + 1),
                "portIndex": port_index,
                "portName": port_name,
                "marketTypeId": read_u8(
                    blob,
                    record_offset + 7,
                    header_size=header_size,
                ),
                "shipyardTypeId": read_u8(
                    blob,
                    record_offset + 8,
                    header_size=header_size,
                ),
                "specialtyGoodRomId": specialty_good_rom_id,
                "specialtyGoodName": (
                    commodity_names[specialty_good_rom_id]
                    if specialty_good_rom_id is not None
                    else None
                ),
                "specialtyPrice": read_u16_le(
                    blob,
                    record_offset - 2,
                    header_size=header_size,
                ),
                "economyRequirement": read_u8(
                    blob,
                    record_offset + 1,
                    header_size=header_size,
                )
                * 10,
            }
        )

    return ports


def build_port_profiles(
    commodity_names: list[str],
    market_types: list[dict[str, Any]],
    ports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    market_by_id = {
        market_type["marketTypeId"]: market_type for market_type in market_types
    }

    for port in ports:
        market_type = market_by_id[port["marketTypeId"]]
        sale_goods: list[dict[str, Any]] = []

        for slot, rom_good_id in enumerate(market_type["soldGoodRomIds"]):
            if rom_good_id is None:
                continue

            sale_goods.append(
                {
                    "slot": slot,
                    "romGoodId": rom_good_id,
                    "name": commodity_names[rom_good_id],
                    "salePrice": market_type["salePrices"][slot],
                    "industryRequirement": market_type["industryRequirements"][slot],
                    "buyBackPrice": market_type["buyBackPrices"][rom_good_id],
                }
            )

        specialty_good = None
        if port["specialtyGoodRomId"] is not None:
            specialty_good = {
                "romGoodId": port["specialtyGoodRomId"],
                "name": commodity_names[port["specialtyGoodRomId"]],
                "salePrice": port["specialtyPrice"],
                "economyRequirement": port["economyRequirement"],
                "marketBuyBackPrice": market_type["buyBackPrices"][
                    port["specialtyGoodRomId"]
                ],
            }

        profiles.append(
            {
                "portId": port["portId"],
                "portIndex": port["portIndex"],
                "portName": port["portName"],
                "marketTypeId": port["marketTypeId"],
                "shipyardTypeId": port["shipyardTypeId"],
                "specialty": specialty_good,
                "saleGoods": sale_goods,
            }
        )

    return profiles


def build_payload(blob: bytes, *, rom_path: Path) -> dict[str, Any]:
    header_size = 512 if len(blob) % 1024 == 512 else 0
    commodity_names = extract_commodity_names(blob, header_size=header_size)
    market_types = extract_market_types(blob, header_size=header_size)
    ports = extract_ports(blob, commodity_names, header_size=header_size)
    port_profiles = build_port_profiles(commodity_names, market_types, ports)

    return {
        "meta": {
            "source": "UWNHRando.java offsets against canonical shared ROM",
            "romPath": str(rom_path),
            "romSha1": hashlib.sha1(blob).hexdigest(),
            "romHasHeader": bool(header_size),
            "commodityCount": COMMODITY_COUNT,
            "marketTypeCount": MARKET_TYPE_COUNT,
            "portCount": PORT_COUNT,
            "supplyPortsIncluded": False,
        },
        "commodities": [
            {"romGoodId": rom_good_id, "name": name}
            for rom_good_id, name in enumerate(commodity_names)
        ],
        "marketTypes": market_types,
        "ports": ports,
        "portProfiles": port_profiles,
    }


def to_ts_literal(value: Any, indent: int = 0) -> str:
    prefix = " " * indent
    if isinstance(value, dict):
        if not value:
            return "{}"
        lines = ["{"]
        items = list(value.items())
        for index, (key, child) in enumerate(items):
            suffix = "," if index < len(items) - 1 else ""
            lines.append(
                f"{prefix}  {json.dumps(str(key))}: {to_ts_literal(child, indent + 2)}{suffix}"
            )
        lines.append(f"{prefix}}}")
        return "\n".join(lines)
    if isinstance(value, list):
        if not value:
            return "[]"
        lines = ["["]
        for index, child in enumerate(value):
            suffix = "," if index < len(value) - 1 else ""
            lines.append(f"{prefix}  {to_ts_literal(child, indent + 2)}{suffix}")
        lines.append(f"{prefix}]")
        return "\n".join(lines)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value)


def render_ts(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    commodities = payload["commodities"]
    market_types = payload["marketTypes"]
    ports = payload["ports"]
    port_profiles = payload["portProfiles"]

    commodity_by_rom_id = {
        str(entry["romGoodId"]): entry for entry in commodities
    }
    market_by_id = {
        str(entry["marketTypeId"]): entry for entry in market_types
    }
    port_by_id = {
        entry["portId"]: entry for entry in ports
    }
    port_profiles_by_id = {
        entry["portId"]: entry for entry in port_profiles
    }

    return "\n".join(
        [
            "/*",
            " * Generated by scripts/extract_rom_trading_data.py",
            f" * Source ROM SHA1: {meta['romSha1']}",
            " */",
            "",
            "export const romTradingDataMeta = "
            f"{to_ts_literal(meta)} as const;",
            "",
            "export const romCommodityData = "
            f"{to_ts_literal(commodities)} as const;",
            "",
            "export const romCommodityByRomId = "
            f"{to_ts_literal(commodity_by_rom_id)} as const;",
            "",
            "export const romMarketTradingData = "
            f"{to_ts_literal(market_types)} as const;",
            "",
            "export const romMarketTradingById = "
            f"{to_ts_literal(market_by_id)} as const;",
            "",
            "export const romPortTradingData = "
            f"{to_ts_literal(ports)} as const;",
            "",
            "export const romPortTradingByPortId = "
            f"{to_ts_literal(port_by_id)} as const;",
            "",
            "export const romPortTradeProfiles = "
            f"{to_ts_literal(port_profiles)} as const;",
            "",
            "export const romPortTradeProfilesByPortId = "
            f"{to_ts_literal(port_profiles_by_id)} as const;",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract canonical ROM-backed trading tables for shared bot/port use."
    )
    parser.add_argument(
        "--rom",
        type=Path,
        default=DEFAULT_ROM_PATH,
        help="Path to the canonical UWNH ROM.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_TS_OUTPUT_PATH,
        help="TS module to write.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUTPUT_PATH,
        help="Shared JSON dataset to write.",
    )
    args = parser.parse_args()

    blob = args.rom.read_bytes()
    payload = build_payload(blob, rom_path=args.rom)
    rendered = render_ts(payload)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered + "\n", encoding="utf-8")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"Wrote {args.out} and {args.json_out} from {args.rom} "
        f"(sha1={payload['meta']['romSha1']}, header={payload['meta']['romHasHeader']})"
    )


if __name__ == "__main__":
    main()
