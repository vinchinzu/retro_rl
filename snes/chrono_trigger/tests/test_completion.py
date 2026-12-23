"""Unit tests for M2 completion detection (Lavos Core victory + sustained credits)."""

from snes.chrono_trigger.ram import (
    C3_NMI,
    CREDITS_MIN_FRAMES,
    CompletionTracker,
    observe,
)


def _blank_wram() -> bytearray:
    ram = bytearray(0x20000)
    ram[0x0500:0x0504] = bytes.fromhex("5c0000c0")  # field NMI
    ram[0x0119] = 15
    ram[0x011F] = 1
    ram[0x2980:0x2983] = bytes([0, 4, 1])
    return ram


def _set_u16(ram: bytearray, ofs: int, val: int) -> None:
    ram[ofs:ofs + 2] = val.to_bytes(2, "little")


def _setup_battle(ram: bytearray, loc: int, foes: dict[int, tuple[int, int]], pc_hp: int = 200) -> None:
    _set_u16(ram, 0x0100, loc)
    ram[0x0500:0x0504] = bytes.fromhex("5c7ce7d1")  # battle NMI
    ram[0x007E] = 1
    ram[0xAF0A:0xAF15] = bytes([0xFF] * 11)
    for slot, cid in enumerate((0, 4, 1)):
        ram[0xAF0A + slot] = cid
        ram[0x96F5 + slot] = 1
        _set_u16(ram, 0x5E30 + slot * 0x80, pc_hp)
        _set_u16(ram, 0x5E32 + slot * 0x80, 300)
    for slot, (eid, hp) in foes.items():
        ram[0xAF0A + slot] = eid
        ram[0x96F5 + slot] = 1
        _set_u16(ram, 0x5E30 + slot * 0x80, hp)
        _set_u16(ram, 0x5E32 + slot * 0x80, max(hp, 1000))


def _set_field(ram: bytearray, loc: int, *, control: int = 1, credits_flag: int = 0, result: int = 0) -> None:
    _set_u16(ram, 0x0100, loc)
    ram[0x0500:0x0504] = bytes.fromhex("5c0000c0")
    ram[0x011F] = control
    ram[0x0BE9] = credits_flag
    ram[0x101EC] = result


def _set_c3(ram: bytearray, arg: int, frame_count: int, exit_flag: int = 0) -> None:
    ram[0x0500:0x0504] = C3_NMI
    ram[0x0384] = arg
    _set_u16(ram, 0x0000, exit_flag)
    _set_u16(ram, 0x0008, frame_count)


def _drive_core_win(tracker: CompletionTracker, f0: int = 100) -> int:
    ram = _blank_wram()
    _setup_battle(ram, 0x1DF, {3: (0xCE, 10000), 7: (0xED, 2000), 9: (0xEF, 30000)})
    tracker.update(observe(bytes(ram)), f0)
    assert not tracker.lavos_core_won
    # True Core (0xEF) KO'd while party survives
    _setup_battle(ram, 0x1DF, {3: (0xCE, 10000), 7: (0xED, 2000), 9: (0xEF, 0)})
    tracker.update(observe(bytes(ram)), f0 + 1)
    assert not tracker.lavos_core_won
    # Winning branch enters 0x052 Ending Selector
    _set_field(ram, 0x052, control=0, result=0)
    tracker.update(observe(bytes(ram)), f0 + 2)
    assert tracker.lavos_core_won
    assert tracker.lavos_core_won_frame == f0 + 2
    return f0 + 3


def test_field_credits_completion_after_core_win():
    tracker = CompletionTracker()
    f = _drive_core_win(tracker)
    ram = _blank_wram()
    # Pre-credits Moonlight Parade (0x050/0x051) has 0BE9 == 0 -> must not count
    _set_field(ram, 0x051, control=0, credits_flag=0)
    for _ in range(200):
        tracker.update(observe(bytes(ram)), f)
        f += 1
    assert not tracker.game_complete
    # Field credits in 0x056 (0BE9 == 1)
    _set_field(ram, 0x056, control=0, credits_flag=1)
    ram[0x1006E] = 2
    for i in range(CREDITS_MIN_FRAMES - 1):
        tracker.update(observe(bytes(ram)), f + i)
        assert not tracker.game_complete
    tracker.update(observe(bytes(ram)), f + CREDITS_MIN_FRAMES - 1)
    assert tracker.game_complete
    assert tracker.credits_start_frame == f
    assert tracker.game_complete_frame == f + CREDITS_MIN_FRAMES - 1


def test_c3_credits_completion_and_frozen_counter_rejected():
    tracker = CompletionTracker()
    f = _drive_core_win(tracker)
    ram = _blank_wram()
    # Frozen C3_FrameCount must NOT advance completion
    _set_c3(ram, 0x2A, frame_count=42)
    for i in range(CREDITS_MIN_FRAMES + 10):
        tracker.update(observe(bytes(ram)), f + i)
    assert not tracker.game_complete
    # Actively ticking C3_FrameCount in 0x2A Balloon credits
    f += CREDITS_MIN_FRAMES + 20
    for i in range(CREDITS_MIN_FRAMES):
        _set_c3(ram, 0x2A, frame_count=100 + i)
        tracker.update(observe(bytes(ram)), f + i)
    assert tracker.game_complete


def test_negatives_never_trigger_completion():
    # 1. Opening attract credits (C3 arg 0x61) without Core win
    t = CompletionTracker()
    ram = _blank_wram()
    for i in range(200):
        _set_c3(ram, 0x61, frame_count=i)
        t.update(observe(bytes(ram)), i)
    assert not t.lavos_core_won and not t.game_complete

    # 2. Castle scenes in 0x1CC or Field credits flag without Core win
    t = CompletionTracker()
    ram = _blank_wram()
    _set_field(ram, 0x1CC, control=0, credits_flag=1)
    for i in range(200):
        t.update(observe(bytes(ram)), i)
    assert not t.lavos_core_won and not t.game_complete

    # 3. Lavos Phase 2 (0x1DB, 0xCB/0xCC/0xCD) win alone
    t = CompletionTracker()
    ram = _blank_wram()
    _setup_battle(ram, 0x1DB, {3: (0xCD, 0), 6: (0xCC, 0), 10: (0xCB, 0)})
    t.update(observe(bytes(ram)), 10)
    _set_field(ram, 0x1DF, control=0, credits_flag=1)
    for i in range(200):
        t.update(observe(bytes(ram)), 20 + i)
    assert not t.lavos_core_won and not t.game_complete

    # 4. Ocean Palace scripted loss (0x1D3, result=1)
    t = CompletionTracker()
    ram = _blank_wram()
    _setup_battle(ram, 0x1D3, {3: (0xEB, 20000)}, pc_hp=0)
    ram[0x101EC] = 1
    t.update(observe(bytes(ram)), 10)
    assert not t.lavos_core_won and not t.game_complete

    # 5. Lavos Core wipe -> Bad Ending (0x1F7, 7F01F1.2)
    t = CompletionTracker()
    ram = _blank_wram()
    _setup_battle(ram, 0x1DF, {3: (0xCE, 10000), 7: (0xED, 2000), 9: (0xEF, 30000)})
    t.update(observe(bytes(ram)), 10)
    _setup_battle(ram, 0x1DF, {3: (0xCE, 10000), 7: (0xED, 2000), 9: (0xEF, 1000)}, pc_hp=0)
    ram[0x101EC] = 1
    t.update(observe(bytes(ram)), 11)
    _set_field(ram, 0x1F7, control=0, result=1)
    ram[0x101F1] = 0x04
    t.update(observe(bytes(ram)), 12)
    assert not t.lavos_core_won and not t.game_complete

    # 6. Core win without credits stays game_complete=False
    t = CompletionTracker()
    _drive_core_win(t)
    assert t.lavos_core_won and not t.game_complete
