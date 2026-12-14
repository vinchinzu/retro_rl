# Plan: Hal's Hole in One Golf

Facts: [STATUS.md](STATUS.md). Commands: [../AGENTS.md](../AGENTS.md).
Metal hole notes: [metal_stroke.md](metal_stroke.md).

## Next

1. M8 Clean cold power-on Amateur stroke-play capture (total **63**, −9) is
   complete; remaining work is optional secondary-mode polish only:
   - Metal Title holes 4 and 10 are still over par on the 2026-07-21 clear
     (total 70). Bring those two to par or better before calling the metal
     bag done. Do not invent Pro overlay numbers.
   - Re-verify VS HAL match-play win condition on the ending scorecard
     (existing `VsHalWin.state` shows `7 DOWN` on-screen despite RAM match tally).
2. Keep `search-hio` off the mission clear path. Clears stay on
   `DeterministicRoutePolicy`.
3. `tasks/routes/pro.py` overlays stay empty until a measured Pro clear
   exists.

## Not this file

M8 Amateur stroke-play cold power-on total 63 (−9) capture facts live in STATUS.
Do not restate them here, and do not replace them with a partial metal card.
