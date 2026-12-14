"""Snes9x save-state helpers for deterministic UWNH state editing."""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path


WRAM_ABSOLUTE_BASE = 0x7E0000
WRAM_SIZE = 0x20000


@dataclass(frozen=True)
class ByteDiffRange:
    """Contiguous changed-byte run inside a snapshot block."""

    start: int
    end: int
    before: bytes
    after: bytes

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def wram_offset(address: int) -> int:
    """Normalize a WRAM address to the 0x00000..0x1FFFF RAM block range."""
    if 0 <= address < WRAM_SIZE:
        return address
    if WRAM_ABSOLUTE_BASE <= address < WRAM_ABSOLUTE_BASE + WRAM_SIZE:
        return address - WRAM_ABSOLUTE_BASE
    raise ValueError(f"Address is outside SNES WRAM: 0x{address:X}")


def count_changed_bytes(before: bytes, after: bytes) -> int:
    """Count byte deltas across two equally-sized or truncatable blocks."""

    limit = min(len(before), len(after))
    changed = sum(1 for index in range(limit) if before[index] != after[index])
    changed += abs(len(before) - len(after))
    return changed


def diff_byte_ranges(before: bytes, after: bytes) -> list[ByteDiffRange]:
    """Group changed bytes into contiguous ranges."""

    limit = min(len(before), len(after))
    changed_indices = [index for index in range(limit) if before[index] != after[index]]

    if len(before) > limit:
        changed_indices.extend(range(limit, len(before)))
    elif len(after) > limit:
        changed_indices.extend(range(limit, len(after)))

    if not changed_indices:
        return []

    ranges: list[ByteDiffRange] = []
    start = end = changed_indices[0]
    for index in changed_indices[1:]:
        if index == end + 1:
            end = index
            continue
        ranges.append(
            ByteDiffRange(
                start=start,
                end=end,
                before=before[start : min(end + 1, len(before))],
                after=after[start : min(end + 1, len(after))],
            )
        )
        start = end = index

    ranges.append(
        ByteDiffRange(
            start=start,
            end=end,
            before=before[start : min(end + 1, len(before))],
            after=after[start : min(end + 1, len(after))],
        )
    )
    return ranges


@dataclass(frozen=True)
class SaveStateArchive:
    header: bytes
    block_order: tuple[str, ...]
    blocks: dict[str, bytes]
    size_fields: dict[str, str]
    compressed: bool
    source_path: Path | None = None

    @classmethod
    def load(cls, path: Path) -> "SaveStateArchive":
        return cls.from_bytes(path.read_bytes(), source_path=path)

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        *,
        source_path: Path | None = None,
    ) -> "SaveStateArchive":
        compressed = raw[:2] == b"\x1f\x8b"
        if compressed:
            raw = gzip.decompress(raw)
        if not raw.startswith(b"#!s9xsnp"):
            origin = source_path if source_path is not None else "<bytes>"
            raise ValueError(f"Not a snes9x snapshot: {origin}")

        header_end = raw.index(b"\n") + 1
        header = raw[:header_end]
        blocks: dict[str, bytes] = {}
        size_fields: dict[str, str] = {}
        block_order: list[str] = []
        pos = header_end
        while pos < len(raw):
            colon1 = raw.index(b":", pos)
            tag = raw[pos:colon1].decode("ascii")
            colon2 = raw.index(b":", colon1 + 1)
            size_field = raw[colon1 + 1 : colon2].decode("ascii")
            size = int(size_field)
            payload = raw[colon2 + 1 : colon2 + 1 + size]
            blocks[tag] = payload
            size_fields[tag] = size_field
            block_order.append(tag)
            pos = colon2 + 1 + size

        return cls(
            header=header,
            block_order=tuple(block_order),
            blocks=blocks,
            size_fields=size_fields,
            compressed=compressed,
            source_path=source_path,
        )

    def require_block(self, tag: str) -> bytes:
        payload = self.blocks.get(tag)
        if payload is None:
            raise ValueError(f"Save state missing {tag} block")
        return payload

    def with_block(self, tag: str, payload: bytes) -> "SaveStateArchive":
        blocks = dict(self.blocks)
        blocks[tag] = payload
        size_fields = dict(self.size_fields)
        block_order = list(self.block_order)
        if tag not in block_order:
            block_order.append(tag)
        size_fields[tag] = f"{len(payload):0{max(1, len(size_fields.get(tag, '000000')))}d}"
        return SaveStateArchive(
            header=self.header,
            block_order=tuple(block_order),
            blocks=blocks,
            size_fields=size_fields,
            compressed=self.compressed,
            source_path=self.source_path,
        )

    def to_bytes(self) -> bytes:
        raw = bytearray(self.header)
        for tag in self.block_order:
            payload = self.blocks[tag]
            width = max(1, len(self.size_fields.get(tag, "")) or 6)
            raw.extend(tag.encode("ascii"))
            raw.extend(b":")
            raw.extend(f"{len(payload):0{width}d}".encode("ascii"))
            raw.extend(b":")
            raw.extend(payload)
        output = bytes(raw)
        if self.compressed:
            return gzip.compress(output, mtime=0)
        return output

    def write(self, path: Path) -> Path:
        path.write_bytes(self.to_bytes())
        return path


@dataclass
class MutableSaveState:
    archive: SaveStateArchive
    ram: bytearray

    @classmethod
    def load(cls, path: Path) -> "MutableSaveState":
        archive = SaveStateArchive.load(path)
        return cls(archive=archive, ram=bytearray(archive.require_block("RAM")))

    @classmethod
    def from_bytes(cls, raw: bytes) -> "MutableSaveState":
        archive = SaveStateArchive.from_bytes(raw)
        return cls(archive=archive, ram=bytearray(archive.require_block("RAM")))

    def save(self, path: Path) -> Path:
        archive = self.archive.with_block("RAM", bytes(self.ram))
        archive.write(path)
        self.archive = archive
        return path

    def to_bytes(self) -> bytes:
        return self.archive.with_block("RAM", bytes(self.ram)).to_bytes()

    def read_u8(self, address: int) -> int:
        return self.ram[wram_offset(address)]

    def read_u16(self, address: int) -> int:
        offset = wram_offset(address)
        return self.ram[offset] | (self.ram[offset + 1] << 8)

    def read_u16_be(self, address: int) -> int:
        offset = wram_offset(address)
        return (self.ram[offset] << 8) | self.ram[offset + 1]

    def read_u24(self, address: int) -> int:
        offset = wram_offset(address)
        return self.ram[offset] | (self.ram[offset + 1] << 8) | (self.ram[offset + 2] << 16)

    def write_u8(self, address: int, value: int) -> None:
        self.ram[wram_offset(address)] = value & 0xFF

    def write_u16(self, address: int, value: int) -> None:
        offset = wram_offset(address)
        self.ram[offset] = value & 0xFF
        self.ram[offset + 1] = (value >> 8) & 0xFF

    def write_u16_be(self, address: int, value: int) -> None:
        offset = wram_offset(address)
        self.ram[offset] = (value >> 8) & 0xFF
        self.ram[offset + 1] = value & 0xFF

    def write_u24(self, address: int, value: int) -> None:
        offset = wram_offset(address)
        self.ram[offset] = value & 0xFF
        self.ram[offset + 1] = (value >> 8) & 0xFF
        self.ram[offset + 2] = (value >> 16) & 0xFF
