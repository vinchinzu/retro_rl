"""Helpers for reproducible Level 4 RAM sweeps on world-map states."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping


@dataclass(frozen=True)
class MemoryRange:
    base: int
    start_index: int
    length: int

    @property
    def end_index(self) -> int:
        return self.start_index + self.length - 1

    @property
    def end_address(self) -> int:
        return self.base + self.length - 1


@dataclass(frozen=True)
class MemoryLayout:
    ranges: tuple[MemoryRange, ...]

    def address_for_index(self, index: int) -> int | None:
        for memory_range in self.ranges:
            if memory_range.start_index <= index <= memory_range.end_index:
                return memory_range.base + (index - memory_range.start_index)
        return None

    def index_for_address(self, address: int) -> int | None:
        for memory_range in self.ranges:
            if memory_range.base <= address <= memory_range.end_address:
                return memory_range.start_index + (address - memory_range.base)
        return None


def build_memory_layout(blocks: Mapping[int, bytes]) -> MemoryLayout:
    offset = 0
    ranges: list[MemoryRange] = []
    for base in sorted(blocks):
        block = blocks[base]
        ranges.append(MemoryRange(base=base, start_index=offset, length=len(block)))
        offset += len(block)
    return MemoryLayout(ranges=tuple(ranges))


def format_hex(value: int | None, width: int = 4) -> str | None:
    if value is None:
        return None
    return f"0x{value:0{width}X}"


def group_contiguous(indices: list[int]) -> list[list[int]]:
    if not indices:
        return []
    groups: list[list[int]] = [[indices[0]]]
    for index in indices[1:]:
        if index == groups[-1][-1] + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def compute_action_exclusive_changes(
    baseline_ram,
    action_ram,
) -> dict[int, tuple[int, int]]:
    limit = min(len(baseline_ram), len(action_ram))
    changes: dict[int, tuple[int, int]] = {}
    for index in range(limit):
        baseline_value = int(baseline_ram[index])
        action_value = int(action_ram[index])
        if baseline_value == action_value:
            continue
        changes[index] = (baseline_value, action_value)
    return changes


def _mirror_key(address: int | None) -> int | None:
    if address is None:
        return None
    if 0x000000 <= address <= 0x001FFF:
        return address
    if 0x7E0000 <= address <= 0x7E1FFF:
        return address - 0x7E0000
    return None


def dedupe_mirrored_records(
    records: list[dict[str, object]],
) -> list[dict[str, object]]:
    kept: dict[tuple[int, str], dict[str, object]] = {}
    passthrough: list[dict[str, object]] = []

    for record in records:
        mirror_key = _mirror_key(record.get("address"))  # type: ignore[arg-type]
        deltas_text = json.dumps(record.get("deltas", {}), sort_keys=True)
        if mirror_key is None:
            passthrough.append(record)
            continue
        key = (mirror_key, deltas_text)
        existing = kept.get(key)
        if existing is None:
            kept[key] = record
            continue
        current_address = record.get("address")
        existing_address = existing.get("address")
        if isinstance(current_address, int) and isinstance(existing_address, int):
            if current_address >= 0x7E0000 and existing_address < 0x7E0000:
                kept[key] = record

    deduped = list(kept.values()) + passthrough
    deduped.sort(
        key=lambda item: (
            int(item.get("hits", 0)),
            int(item.get("max_abs_delta", 0)),
        ),
        reverse=True,
    )
    return deduped


def rank_changed_bytes(
    probe_changes: Mapping[str, Mapping[int, tuple[int, int]]],
    layout: MemoryLayout,
    *,
    limit: int = 64,
) -> list[dict[str, object]]:
    per_index: dict[int, dict[str, int]] = {}
    for label, changes in probe_changes.items():
        for index, (baseline_value, action_value) in changes.items():
            per_index.setdefault(index, {})[label] = action_value - baseline_value

    ranked: list[dict[str, object]] = []
    for index, deltas in per_index.items():
        address = layout.address_for_index(index)
        ranked.append(
            {
                "index": index,
                "index_hex": format_hex(index, width=4),
                "address": address,
                "address_hex": format_hex(address, width=6),
                "hits": len(deltas),
                "max_abs_delta": max(abs(delta) for delta in deltas.values()),
                "deltas": dict(sorted(deltas.items())),
            }
        )

    ranked.sort(
        key=lambda item: (
            int(item["hits"]),
            int(item["max_abs_delta"]),
        ),
        reverse=True,
    )
    return dedupe_mirrored_records(ranked)[:limit]


def summarize_changed_ranges(
    changes: Mapping[int, tuple[int, int]],
    layout: MemoryLayout,
    *,
    limit: int = 32,
) -> list[dict[str, object]]:
    groups = group_contiguous(sorted(changes))
    rows: list[dict[str, object]] = []
    for group in groups[:limit]:
        start_index = group[0]
        end_index = group[-1]
        start_address = layout.address_for_index(start_index)
        end_address = layout.address_for_index(end_index)
        sample_before = [changes[index][0] for index in group[:8]]
        sample_after = [changes[index][1] for index in group[:8]]
        rows.append(
            {
                "start_index": start_index,
                "start_index_hex": format_hex(start_index, width=4),
                "end_index": end_index,
                "end_index_hex": format_hex(end_index, width=4),
                "start_address": start_address,
                "start_address_hex": format_hex(start_address, width=6),
                "end_address": end_address,
                "end_address_hex": format_hex(end_address, width=6),
                "length": len(group),
                "sample_before": sample_before,
                "sample_after": sample_after,
            }
        )
    return rows


def find_turn_opposed_candidates(
    ranked_bytes: list[dict[str, object]],
    *,
    left_labels: tuple[str, ...],
    right_labels: tuple[str, ...],
    excluded_labels: tuple[str, ...] = (),
    limit: int = 24,
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for record in ranked_bytes:
        deltas = record["deltas"]
        if not isinstance(deltas, dict):
            continue
        left_deltas = [int(deltas[label]) for label in left_labels if label in deltas]
        right_deltas = [int(deltas[label]) for label in right_labels if label in deltas]
        if not left_deltas or not right_deltas:
            continue
        if any(label in deltas for label in excluded_labels):
            continue
        left_mean = sum(left_deltas) / len(left_deltas)
        right_mean = sum(right_deltas) / len(right_deltas)
        if left_mean == 0 or right_mean == 0:
            continue
        if left_mean * right_mean >= 0:
            continue
        score = abs(left_mean) + abs(right_mean)
        candidates.append(
            {
                **record,
                "left_mean_delta": left_mean,
                "right_mean_delta": right_mean,
                "turn_score": score,
            }
        )

    candidates.sort(key=lambda item: float(item["turn_score"]), reverse=True)
    return candidates[:limit]


def find_forward_dominant_candidates(
    ranked_bytes: list[dict[str, object]],
    *,
    forward_labels: tuple[str, ...],
    turn_labels: tuple[str, ...],
    excluded_labels: tuple[str, ...] = (),
    limit: int = 24,
    min_ratio: float = 2.0,
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for record in ranked_bytes:
        deltas = record["deltas"]
        if not isinstance(deltas, dict):
            continue
        if any(label in deltas for label in excluded_labels):
            continue
        forward = [abs(int(deltas[label])) for label in forward_labels if label in deltas]
        if not forward:
            continue
        turn = [abs(int(deltas[label])) for label in turn_labels if label in deltas]
        forward_mean = sum(forward) / len(forward)
        turn_mean = (sum(turn) / len(turn)) if turn else 0.0
        if turn_mean and forward_mean < turn_mean * min_ratio:
            continue
        candidates.append(
            {
                **record,
                "forward_mean_delta": forward_mean,
                "turn_mean_delta": turn_mean,
                "forward_score": forward_mean - turn_mean,
            }
        )

    candidates.sort(key=lambda item: float(item["forward_score"]), reverse=True)
    return candidates[:limit]
