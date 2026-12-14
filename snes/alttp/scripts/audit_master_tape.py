"""Independent zero-harness audit of an ALttP Clean master tape from power-on.

Deliberately imports NOTHING from ``alttp.splice``, ``alttp.routes``,
``alttp.opening_route``, or ``alttp.dungeon``. It boots ``Zelda3-Snes`` from
``State.NONE`` with blank SRAM, blocks all state loads and RAM writes, feeds
each raw 12-button row of ``<stem>.npz`` to ``env.step`` once, tracks deaths,
HP, pendants, crystals, progress, and room/screen, and checks exact
``endpoint_sha256`` and ``tape_sha256`` against ``<stem>.json``.

    uv run python snes/alttp/scripts/audit_master_tape.py --stem snes/alttp/recordings/mainline/v0_c9_clean
    uv run python snes/alttp/scripts/audit_master_tape.py --stem ... --video out.mp4
    uv run python snes/alttp/scripts/audit_master_tape.py --stem ... --headed --from-frame 35000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import stable_retro as retro

GAME = "Zelda3-Snes"
GAME_DIR = Path(__file__).resolve().parents[1]
INTEGRATION_ROOT = GAME_DIR / "custom_integrations"
REC_DIR = GAME_DIR / "recordings"
USA_ROM_SHA1 = "6d4f10a8b10e10dbe624cb23cf03b88bb8252973"
WRAM_HI_BASE = 16384


def _widx(offset: int) -> int:
    return offset if offset < 0x2000 else WRAM_HI_BASE + offset


def _u8(ram: np.ndarray, offset: int) -> int:
    return int(ram[_widx(offset)])


def _u16(ram: np.ndarray, offset: int) -> int:
    i = _widx(offset)
    return int(ram[i]) | (int(ram[i + 1]) << 8)


def _repair_slot(slot_data: bytes) -> bytes:
    slot = bytearray(slot_data)
    slot[0x4FC:0x500] = b"\x00\x00\x00\x00"
    checksum = sum(slot[:0x4FE]) & 0xFFFF
    inverse = (0xFFFF - checksum) & 0xFFFF
    slot[0x4FC] = inverse & 0xFF
    slot[0x4FD] = (inverse >> 8) & 0xFF
    slot[0x4FE] = checksum & 0xFF
    slot[0x4FF] = (checksum >> 8) & 0xFF
    return bytes(slot)


def _build_blank_sram() -> bytes:
    sram = bytearray(0x2000)
    primary = _repair_slot(bytes(sram[0x000:0x500]))
    backup = _repair_slot(bytes(sram[0xF00:0x1400]))
    sram[0x000:0x500] = primary
    sram[0xF00:0x1400] = backup
    return bytes(sram)


def _inject_blank_sram(env: Any) -> None:
    state = env.em.get_state()
    idx = state.find(b"\n") + 1 if state[:2] == b"#!" else 0
    sra_offset = sra_size = None
    while idx + 10 < len(state):
        if state[idx + 3 : idx + 4] == b":" and state[idx + 10 : idx + 11] == b":":
            try:
                tag = state[idx : idx + 3].decode("ascii")
                size = int(state[idx + 4 : idx + 10].decode("ascii"))
                data_offset = idx + 11
                if 0 <= size and data_offset + size <= len(state):
                    if tag == "SRA":
                        sra_offset, sra_size = data_offset, size
                        break
                    idx = data_offset + size
                    continue
            except Exception:
                pass
        idx += 1
    if sra_offset is None or sra_size is None:
        raise RuntimeError("Snes9x state does not contain an SRA block")
    sram = _build_blank_sram()
    modified = bytearray(state)
    modified[sra_offset : sra_offset + len(sram)] = sram
    if sra_size >= 0xF00 + 0x500:
        modified[sra_offset + 0xF00 : sra_offset + 0xF00 + 0x500] = sram[:0x500]
    env.em.set_state(bytes(modified))


def _endpoint_digest(env: Any) -> str:
    ram = np.asarray(env.get_ram(), dtype=np.uint8)
    digest = hashlib.sha256()
    digest.update(ram.tobytes())
    digest.update(env.em.get_state())
    return digest.hexdigest()


def _install_clean_guards(env: Any, counters: dict[str, int]) -> tuple[Any, Any]:
    orig_em, orig_data = env.em, env.data

    def block_load(*_a: Any, **_k: Any) -> NoReturn:
        counters["state_loads"] += 1
        raise RuntimeError("Zero-harness audit forbids state loads")

    def block_write(*_a: Any, **_k: Any) -> NoReturn:
        counters["ram_writes"] += 1
        raise RuntimeError("Zero-harness audit forbids RAM writes")

    class _RoEm:
        set_state = staticmethod(block_load)
        load_state = staticmethod(block_load)
        set_ram = staticmethod(block_write)

        def __getattr__(self, name: str) -> Any:
            return getattr(orig_em, name)

    class _RoMem:
        assign = staticmethod(block_write)

        def __getattr__(self, name: str) -> Any:
            return getattr(orig_data.memory, name)

    class _RoData:
        memory = _RoMem()
        set_value = staticmethod(block_write)

        def __getattr__(self, name: str) -> Any:
            return getattr(orig_data, name)

    env.em = _RoEm()
    env.data = _RoData()
    return orig_em, orig_data


def _make_power_on_env() -> Any:
    retro.data.Integrations.add_custom_path(str(INTEGRATION_ROOT))
    env = retro.make(
        GAME,
        state=retro.State.NONE,
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        render_mode="rgb_array",
        use_restricted_actions=retro.Actions.ALL,
    )
    env.reset()
    _inject_blank_sram(env)
    return env


def resolve_stem(raw_stem: str) -> Path:
    stem = Path(raw_stem)
    if stem.suffix in (".json", ".npz"):
        stem = stem.with_suffix("")
    if not stem.with_suffix(".json").is_file():
        alt = REC_DIR / stem
        if alt.with_suffix(".json").is_file():
            stem = alt
    return stem


def audit_stem(
    stem: Path,
    *,
    video: Path | None = None,
    video_layout: str = "native",
    headed: bool = False,
    from_frame: int = 0,
    max_frames: int = 0,
) -> dict[str, Any]:
    started = time.monotonic()
    report = json.loads(stem.with_suffix(".json").read_text())
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        key = "actions" if "actions" in data.files else "buttons"
        tape = np.ascontiguousarray(np.asarray(data[key], dtype=np.int8))
    if tape.ndim != 2 or tape.shape[1] != 12 or not np.isin(tape, (0, 1)).all():
        raise ValueError(f"invalid SNES-12 binary tape shape {tape.shape}")

    actual_tape_sha256 = hashlib.sha256(tape.tobytes()).hexdigest()
    expected_tape_sha256 = report.get("tape_sha256")
    tape_digest_ok = expected_tape_sha256 is None or actual_tape_sha256 == expected_tape_sha256

    rom = (INTEGRATION_ROOT / GAME / "rom.sfc").resolve()
    rom_sha1 = hashlib.sha1(rom.read_bytes()).hexdigest()
    rom_vanilla = rom_sha1 == USA_ROM_SHA1

    frames = len(tape) if not max_frames else min(max_frames, len(tape))
    env = _make_power_on_env()
    counters = {"state_loads": 0, "ram_writes": 0}
    orig_em, orig_data = _install_clean_guards(env, counters)

    writer = None
    deaths = 0
    in_death = False
    death_frames: list[int] = []
    credits_reached = False
    min_hp: int | None = None
    prev_hp: int | None = None

    try:
        if video is not None:
            from retro_harness.video import FrameVideoWriter, VideoCaptureConfig

            cfg = (
                VideoCaptureConfig.youtube()
                if video_layout == "youtube"
                else VideoCaptureConfig(scale=3, preset="veryfast")
            )
            h, w = env.observation_space.shape[:2]
            audio_rate = env.em.get_audio_rate() * cfg.fps / env.em.get_screen_rate()
            writer = FrameVideoWriter(
                video,
                width=w,
                height=h,
                fps=cfg.fps,
                scale=cfg.scale,
                crf=cfg.crf,
                preset=cfg.preset,
                audio_rate=audio_rate,
                footer=cfg.footer,
                layout=cfg.layout,
            )

        for i in range(frames):
            if headed and i == from_frame:
                from retro_harness.headed import attach_headed

                attach_headed(env, title="ALttP Clean Master Tape Audit", speed=1.0)
            obs = env.step(tape[i])[0]
            if writer is not None and i >= from_frame:
                writer.write(obs, audio=env.em.get_audio(), action=tape[i], frame_index=i)

            ram = np.asarray(env.get_ram(), dtype=np.uint8)
            mode = _u8(ram, 0x10)
            hp = _u8(ram, 0xF36D)
            if mode in (0x19, 0x1A):
                credits_reached = True
            dead = mode == 0x12 or (mode in (0x07, 0x09) and hp == 0 and prev_hp is not None and prev_hp > 0)
            if dead and not in_death:
                deaths += 1
                death_frames.append(i + 1)
                in_death = True
            elif not dead and mode in (0x07, 0x09) and hp > 0:
                in_death = False
            if mode in (0x07, 0x09):
                if hp > 0:
                    min_hp = hp if min_hp is None else min(min_hp, hp)
                prev_hp = hp

            if i > 0 and i % 15000 == 0:
                indoors = bool(_u8(ram, 0x1B))
                loc = f"room=0x{_u16(ram, 0xA0):02X}" if indoors else f"screen=0x{_u8(ram, 0x8A):02X}"
                print(
                    f"frame {i:>7}/{frames} {loc} hp={hp}/{_u8(ram, 0xF36C)} "
                    f"prog={_u8(ram, 0xF3C5)} pend=0x{_u8(ram, 0xF374):02X} crys=0x{_u8(ram, 0xF37A):02X}",
                    flush=True,
                )

        if writer is not None:
            writer.close()

        ram = np.asarray(env.get_ram(), dtype=np.uint8)
        final = {
            "game_mode": _u8(ram, 0x10),
            "submodule": _u8(ram, 0x11),
            "indoors": bool(_u8(ram, 0x1B)),
            "room_id": _u16(ram, 0xA0),
            "room_base_id": _u16(ram, 0xA0) & 0xFF,
            "screen_id": _u8(ram, 0x8A),
            "dark_world": bool(_u8(ram, 0x0FFF)),
            "x": _u16(ram, 0x22),
            "y": _u16(ram, 0x20),
            "hp": _u8(ram, 0xF36D),
            "max_hp": _u8(ram, 0xF36C),
            "sword": _u8(ram, 0xF359),
            "lamp": _u8(ram, 0xF34A),
            "keys": _u8(ram, 0xF36F),
            "pendants": _u8(ram, 0xF374),
            "crystals": _u8(ram, 0xF37A),
            "progress": _u8(ram, 0xF3C5),
        }
        actual_endpoint = _endpoint_digest(env)
    finally:
        env.em = orig_em
        env.data = orig_data
        env.close()

    full_run = frames == len(tape)
    expected_endpoint = report.get("endpoint_sha256")
    endpoint_matches = (not full_run) or (expected_endpoint == actual_endpoint)
    fs = report.get("final_state") or {}
    mismatches = (
        {k: (final[k], fs[k]) for k in final if k in fs and final[k] != fs[k]}
        if full_run and fs
        else {}
    )
    alive_ok = credits_reached or final["hp"] > 0
    ok = bool(
        rom_vanilla
        and tape_digest_ok
        and counters["state_loads"] == 0
        and counters["ram_writes"] == 0
        and deaths == 0
        and endpoint_matches
        and not mismatches
        and (alive_ok if full_run else True)
    )
    return {
        "result": "PASS" if ok else "FAIL",
        "ok": ok,
        "stem": str(stem),
        "frames": frames,
        "full_tape_frames": int(len(tape)),
        "partial": not full_run,
        "rom_sha1": rom_sha1,
        "rom_vanilla": rom_vanilla,
        "tape_sha256": actual_tape_sha256,
        "tape_digest_ok": tape_digest_ok,
        "endpoint_sha256": actual_endpoint,
        "expected_endpoint_sha256": expected_endpoint,
        "endpoint_matches": endpoint_matches,
        "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"],
        "deaths": deaths,
        "death_frames": death_frames,
        "min_hp": min_hp,
        "credits_reached": credits_reached,
        "final": final,
        "final_mismatches": mismatches,
        "wall_seconds": round(time.monotonic() - started, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stem", required=True, help="Master tape stem (path or relative to recordings/)")
    ap.add_argument("--video", type=Path, default=None, help="Encode MP4 during the same power-on pass")
    ap.add_argument("--video-layout", choices=("native", "youtube"), default="native")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--from-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="Print JSON summary only")
    args = ap.parse_args(argv)

    stem = resolve_stem(args.stem)
    res = audit_stem(
        stem,
        video=args.video,
        video_layout=args.video_layout,
        headed=args.headed,
        from_frame=args.from_frame,
        max_frames=args.max_frames,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        f = res["final"]
        loc = f"room=0x{f['room_id']:02X}" if f["indoors"] else f"screen=0x{f['screen_id']:02X}"
        print(f"ROM sha1={res['rom_sha1']} vanilla={res['rom_vanilla']}")
        print(f"tape_sha256={res['tape_sha256']} match={res['tape_digest_ok']}")
        print(f"endpoint_sha256={res['endpoint_sha256']} match={res['endpoint_matches']}")
        print(
            f"final {loc} ({f['x']},{f['y']}) hp={f['hp']}/{f['max_hp']} "
            f"sword={f['sword']} lamp={f['lamp']} prog={f['progress']} "
            f"pend=0x{f['pendants']:02X} crys=0x{f['crystals']:02X}"
        )
        print(
            f"CLEAN AUDIT: {res['state_loads']}L/{res['ram_writes']}W/{res['deaths']}D "
            f"frames={res['frames']} ({res['wall_seconds']}s) RESULT={res['result']}"
        )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
