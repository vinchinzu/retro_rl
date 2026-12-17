"""Controller primitives for the optimized Toys route (libretro SNES button order)."""

from __future__ import annotations

from toys.ram import MinigameSnapshot

UP, DOWN, LEFT, RIGHT, FIRE = 16, 32, 64, 128, 256


def aim_spray(mg: MinigameSnapshot, last: MinigameSnapshot | None = None, lead: int = 8) -> int:
    """Lead the moving elephant while spraying. Switch to the lens on the first eye hit.

    The crosshair moves four pixels per frame. Predict the scroll during water
    flight, limiting the estimate at direction changes. The shutter starts
    opening as soon as one eye closes, so start moving down immediately.
    """
    if not mg.active or not mg.camera_alive:
        return 0
    sx, sy = mg.scroll_x, mg.scroll_y
    if last is not None:
        sx += lead * min(3, max(-3, sx - last.scroll_x))
        sy += lead * min(3, max(-3, sy - last.scroll_y))
    lens = mg.shutter <= 1 or mg.eye_left_closed or mg.eye_right_closed
    tx, ty = (124, 148) if lens else (102, 90)
    dx = tx + 256 - sx - mg.crosshair_x
    dy = ty + 256 - sy - mg.crosshair_y
    horizontal = RIGHT if dx > 2 else LEFT if dx < -2 else 0
    vertical = DOWN if dy > 2 else UP if dy < -2 else 0
    return FIRE | horizontal | vertical


SPRAY_DIRS = (0, UP, DOWN, LEFT, RIGHT, UP | LEFT, UP | RIGHT, DOWN | LEFT, DOWN | RIGHT)
SPRAY_EYES = ((102, 90), (150, 90))
SPRAY_LENS = (124, 148)


def _spray_score(mg: MinigameSnapshot, prev: tuple[int, int], lead: int, wd: int, eye_bonus: int) -> float:
    vx = max(-4, min(4, mg.scroll_x - prev[0]))
    vy = max(-4, min(4, mg.scroll_y - prev[1]))
    sx, sy = mg.scroll_x + vx * lead, mg.scroll_y + vy * lead
    eye_closed = mg.eye_left_closed or mg.eye_right_closed
    targets = (SPRAY_LENS,) if (eye_closed or mg.shutter < 3) else SPRAY_EYES
    d = min(max(abs(tx + 256 - sx - mg.crosshair_x), abs(ty + 256 - sy - mg.crosshair_y)) for tx, ty in targets)
    return -mg.camera_alive * 1000 + (eye_bonus if eye_closed else 0) + (3 - mg.shutter) * 60 - d * wd


def spray_beam(em, wram, *, width: int = 32, hold: int = 3, lead: int = 8, wd: int = 3,
               eye_bonus: int = 300, limit: int = 2400) -> list[int]:
    """Beam-search the spray minigame from the current state; return the button masks.

    Every node fires and holds one of nine directions for ``hold`` frames. Nodes
    are scored on remaining lens life, closed eyes, shutter and the distance to
    the predicted target (nearest open eye, else the lens), and diversified by
    crosshair cell. Width 32 cleared the first Warehouse camera in 435 frames
    against 559 for ``aim_spray``. The emulator is left at the start state.
    """
    from toys.ram import read_minigame_snapshot

    start = em.get_fast_state()
    mg0 = read_minigame_snapshot(wram)
    beam = [(start, [], (mg0.scroll_x, mg0.scroll_y))]
    try:
        for _ in range(limit // hold):
            kids = []
            for state, tape, prev in beam:
                for d in SPRAY_DIRS:
                    em.set_state(state)
                    for _ in range(hold):
                        em.step_mask(FIRE | d)
                    mg = read_minigame_snapshot(wram)
                    masks = tape + [FIRE | d] * hold
                    if mg.camera_alive == 0:
                        return masks
                    kids.append((_spray_score(mg, prev, lead, wd, eye_bonus), mg.crosshair_x // 6,
                                 mg.crosshair_y // 6, em.get_fast_state(), masks, (mg.scroll_x, mg.scroll_y)))
            kids.sort(key=lambda k: -k[0])
            seen: set[tuple[int, int]] = set()
            beam = []
            for _, cx, cy, state, tape, scroll in kids:
                if (cx, cy) not in seen:
                    seen.add((cx, cy))
                    beam.append((state, tape, scroll))
                    if len(beam) >= width:
                        break
        raise RuntimeError("spray beam did not empty the lens")
    finally:
        em.set_state(start)
