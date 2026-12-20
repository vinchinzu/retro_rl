# RAM map — Metroid (NES)

Sources: Data Crystal, Dirty McDingus disassembly, live fceumm / fastcore probes
(2026-07-27 through 2026-12-18).

## System RAM (`env.get_ram()`, 2 KiB, `$0000–$07FF`)

| Addr | Name | Notes |
|------|------|-------|
| `$001D` | Engine mode | `0` = gameplay, `1` = title / password / ending screen |
| `$001E` | Game mode | `3` = playing, `4`/`6` = death/game over, `5` = paused, `7` = ending/escape complete, `8` = intro settle, `9` = item fanfare |
| `$001F` | Title / ending submode | `>= 0x1D` (`29`) on Mission Complete / Credits ending screen |
| `$0031` | Paused | `1` = paused |
| `$0049` | Scroll direction | Used with `$00FC`/`$00FD` for continuous monotonic `world_x`/`world_y` |
| `$004D` | Samus direction | `0` = right, `1` = left |
| `$004F` | Map Y | Grid row (`0..31`) |
| `$0050` | Map X | Grid column (`0..31`); Start=`(3,14)`, Morph=`(1,14)`, Tourian entry=`(3,4)`, Mother Brain=`(2,11)`, Escape Elevator=`(1,3)` |
| `$0051/$0052` | Screen X/Y | Often stale; prefer object coords `$030E`/`$030D` |
| `$0056` | In door | `0` = normal room, nonzero during horizontal door scroll transitions |
| `$0074` | Area | `$00`/`$10` Brinstar, `$11` Norfair, `$12` Kraid's Lair, `$13` Tourian, `$14` Ridley's Lair |
| `$0098` | Mother Brain status | `1` = alive intact, `2` = damaged, `3` = 32nd hit reached / dying, `4–6` = explosion & Time Bomb banner, `0` after `6` = Time Bomb countdown running & left escape door open |
| `$0099` | Mother Brain hit counter | Counts missile hits `0 -> 32` (`0x20`) directly on Mother Brain (after breaking right glass tile); reused as explosion/banner frame counter after defeat |
| `$00FC` | Scroll Y | Vertical camera scroll pixel offset (`0..239`) |
| `$00FD` | Scroll X | Horizontal camera scroll pixel offset (`0..255`) |
| `$0106/$0107` | Health BCD | Fixed-point `###.#`; read via `read_health()` |
| `$010E` | Missiles enabled | `0` = beam, `1` = missiles selected (`SELECT` toggle) |
| `$0300` | Samus status | `0` = standing/grounded, `1` = running/midair, `3` = morph ball, `5` = door transition, `7` = dead/dying, `9` = riding elevator |
| `$0308/$0309` | Samus VY / VX | Vertical / horizontal velocity (`VY == 0` with `st == 0` confirms grounded) |
| `$030D/$030E` | Samus room Y / X | Active sprite screen coordinates (`sy`, `sx`) |
| `$03D0/$03E0/$03F0` | Projectile slots | `9` = active placed Morph Ball bomb |
| `$0400–$045F` | Enemy slots (6 × 16 B) | `+0x00` Y, `+0x01` X, `+0x0B` enemy HP (e.g. Kraid/Ridley HP at `$040B`) |
| `$0758–$077F` | Zebetite slots (5 × 8 B) | Tourian Mother Brain chamber barriers: `$0758 + i*8` for `i = 0..4`; `+0` status (`0` = unspawned/offscreen, `1` = alive, `3` = destroyed), `+3` missile hits taken (`0..8`), `+4` regeneration countdown timer (`60` frames) |

## Cartridge WRAM (`env.read_ram()` offset `0x0800 + (addr - 0x6000)`)

| Addr | `read_ram()` Offset | Name | Notes |
|------|---------------------|------|-------|
| `$6877` | `0x1077` | Energy tanks | Owned Energy Tanks (`tanks * 100 + 99` max HP) |
| `$6878` | `0x1078` | Equipment bitmask | `$01` Bombs, `$02` High Jump, `$04` Long Beam, `$08` Screw Attack, `$10` Morph Ball, `$20` Varia, `$40` Wave Beam, `$80` Ice Beam |
| `$6879` | `0x1079` | Missiles | Current missile count |
| `$687A` | `0x107A` | Missile capacity | Max missile capacity (`165` in verified Any% run) |
| `$687B` | `0x107B` | Kraid statue / boss flag | `& 0x01` = Kraid defeated; `& 0x80` = Kraid statue raised in `(4,2)` |
| `$687C` | `0x107C` | Ridley statue / boss flag | `& 0x02` = Ridley defeated; `& 0x80` = Ridley statue raised in `(4,2)` |
| `$6883` | `0x1083` | Game beaten flag | `> 0` (`1`) upon completing Escape Elevator and entering the Ending / Mission Complete sequence |

## Tourian / Endgame Mechanics Verified Live

- Without Varia Suit, Tourian Rinkas/enemies deal **30 damage** per hit.
- Tourian entry door `(3,7)->(4,7)` is a **10-missile yellow-orange door**; internal Tourian red doors `(9,7)->(10,7)` and `(10,11)->(9,11)` open in **5 missiles**; Mother Brain's chamber door `(5,11)->(4,11)` and the post-fight escape door `(2,11)->(1,11)` are **blue doors** (1 beam shot).
- Each of the 5 Zebetites takes **8 missiles** (`$0758 + i*8 + 3`: `0 -> 8`) and regenerates if firing pauses for >60 frames.
- Mother Brain's right glass tile shatters in **5 missiles**, and Mother Brain herself takes **32 missiles** (`$0099`: `0 -> 32`) aimed at eye/brain height (`sy ~ 95..118`).
- After `$0098` transitions `3 -> 4 -> 5 -> 6 -> 0`, the Time Bomb starts (`999` ticks) and the left wall opens into Escape Shaft `(1,11) -> (1,3)` where pressing `UP` on the Escape Elevator triggers the Mission Complete ending (`$6883 == 1`, `$001D == 1`, `$001E == 7`, `$001F == 0x1D`).
