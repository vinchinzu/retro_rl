# EarthBound — Verified Status

| Field | Value |
|---|---|
| Current maturity | M1 (continuous cold power-on verified through `OnettDaybreak`; segment-verified end-to-end through **Giygas (`win_giygas=True`) and `PLAY_CREDITS` (`game_complete=True`)**!) |
| Last verification | 2026-12-23 (section soaks only; no full cold run passes, see plan.md HANDOFF) |
| Runtime / intervention | Bronze / Clean |
| Start / last goal | Cold power-on -> Onett -> Twoson -> Happy Happy Village (Carpainter + Paula) -> Chaos Theater -> Threed (`ThreedEntry`) -> Winters Jeff Rescue (`ThreedJeffRescued`) -> **Endgame OOB Leg A** (`DOOR_ENTRY_903` Lost Underworld `FLG_TLPT_DKFD` + `Horn of Life` + `Sea Pendant` -> Death Warp -> Magicant `Magicant Bat` + **Ness's Nightmare** `FLG_WIN_OSCAR` -> **`SaturnTeleportReady`**) -> **Endgame OOB Leg C** (Saturn Doctor -> PD1 -> Onett Meteorite -> Lost UW Lv53 -> PD2/PD3 -> Cave of the Past -> **Giygas** `FLG_WIN_GIEGU` -> Onett Mom ×2 -> **`PLAY_CREDITS`**) |
| Continuous route length | 36/36 cold power-on verified (`onett_daybreak_v1`, `42,806f`, `0` loads / `0` writes); **Endgame OOB Leg A** (`ThreedJeffRescued -> UnlockSaturnTeleport`, 75/75 steps, `183,130f`, `0` writes / `1` initial load); **Endgame OOB Leg C** (`SaturnTeleportReady -> WaitPlayCredits`, 53/53 steps, `246,380f`, `0` writes / `1` initial load, `win_giygas=True`, `game_complete=True`) |
| State loads / RAM writes | 0 / 0 (for continuous runs; `--state` used for development pins only) |

## Verified Results

- **M0 (Contract):** Target ROM verified (`roms/EarthBound.smc` -> `roms/EarthBound.sfc`,
  US v1.0 unheadered FastHiROM, `3,145,728` bytes, SHA-1
  `d67a8ef36ef616bc39306aa1b486e1bd3047815a`). Primary-source dossier compiled
  in [dossier.md](dossier.md) from `Herringway/ebsrc`.
- **M1 (Integration, boot, and Onett Prologue):** Continuous cold power-on
  verified (`onett_daybreak_v1`, 36/36 steps, `42,806` frames, `0` state loads,
  `0` RAM writes, `piracy_flag == 0`).
- **Onett Main -> Twoson -> Happy Happy Village -> Threed (`ThreedEntry`):**
  Segment-verified and pinned through Frank & Frankystein Mk II, Giant Step
  (Titanic Ant), Police Station (Captain Strong), Apple Kid, Peaceful Rest
  Valley + Pencil Eraser, Franklin Badge, Mr. Carpainter, Paula rescue, Everdred
  Wad of Bills skip, Chaos Theater show, and Runaway Five bus to Threed
  (`ThreedEntry`, `pos=(5533, 9388)`, Lv14 `120/120 HP`, `40/40 PP`, `$52/$502`,
  `FLG_TLPT_THRK == True`).
- **Threed Hotel Ambush -> Jeff in Winters -> Threed Prison Rescue (`ThreedJeffRescued`):**
  Segment-verified and pinned through Threed Hotel ambush, Snow Wood, Bubble
  Monkey, Tessie, Brick Road, Stonehenge Caves 1/2/3, Dr. Andonuts' Lab, Sky
  Runner (`FLG_JEFF == 1`), Threed Prison unlock (`FLG_THRK_PRISON_OPEN == 1`),
  and Threed Tunnel exit (**`ThreedJeffRescued`**, `pos=(6024, 8576)`).
  Brick Road forced-flee fix (`flee_trash=False` + solo-Jeff guard) applied;
  continuous `ThreedEntry -> ThreedJeffRescued` verification pending.
- **Endgame OOB Leg A (`ThreedJeffRescued -> SaturnTeleportReady`):**
  **Continuously verified** (`verify_lu_magicant`, **75/75 steps**, `183,130`
  frames, `0` RAM writes, `1` initial load, `32` battles won).
  Fixed `DebugStairs30HP` freeze (Dad's 2-hour phone call `MSG_SYS_PAPA_2H`,
  `PENDING_INTERACTIONS != 0`) and reordered Lost Underworld (`DOOR_ENTRY_903`,
  `FLG_TLPT_DKFD=True`, `Horn of Life`, `Sea Pendant` 100% Fire/Freeze/Flash
  immunity) **before** Magicant (since `DefeatNessNightmare` permanently breaks
  the Sound Stone), returning to Threed Drugstore via clean Game Over → Continue
  ("Yes") death-warp, then Stairs Glitch #2 → Magicant → `Magicant Bat` →
  Ness's Nightmare (`FLG_WIN_OSCAR=True`) → `UnlockSaturnTeleport`
  (**`SaturnTeleportReady`**, Lv 50 Ness `543/543 HP`, `366/412 PP`,
  `$1,981/$17,969`, `TELEPORT_ALPHA` & `TELEPORT_BETA` unlocked,
  `FLG_TLPT_DKFD=True`, `FLG_TLPT_BAKA=True`, Dr. Andonuts `npc=728` spawned).
- **Endgame OOB Leg C (`SaturnTeleportReady -> WaitPlayCredits`):**
  **Continuously verified** (`legc_COMPLETE_VERIFIED`, **53/53 steps**,
  `246,380` frames, `0` RAM writes, `1` initial load, `24` battles won,
  **`win_giygas=True`, `game_complete=True`, `piracy_flag=0`**, Lv 53 Ness
  `572/572 HP`, `414/422 PP`, `$1,981/$24,504`).
  Covers Saturn Valley Free Doctor → PD1 (`FLG_INFO_XYZ`) → Onett Meteorite
  (`tp_freeze=True`) → Lost Underworld Lv 53 grind (`PSI_HEALING_GAMMA`) →
  PD2/PD3 (`FLG_STEP_PAST`) → Cave of the Past → **Giygas** (`FLG_WIN_GIEGU`,
  Phase 1–3 with paralysis cure, rolling-HP pause, Franklin Badge reflection,
  and Paula `Pray` ×9) → Onett Mom ×2 (`npc=14`) → **`PLAY_CREDITS`**.
- **Offline tests:** `snes/earthbound/tests/test_ram.py` (5/5 passed);
  `compileall snes/earthbound` clean.

## Evidence

- [Onett Daybreak report](../recordings/onett_daybreak_v1/report.json)
- [Endgame OOB Leg A continuous report](../recordings/verify_lu_magicant/report.json) (`ThreedJeffRescued -> UnlockSaturnTeleport`, 75/75 OK)
- [Endgame OOB Leg C continuous report](../recordings/legc_COMPLETE_VERIFIED/report.json) (`SaturnTeleportReady -> WaitPlayCredits`, 53/53 OK, `win_giygas=True`, `game_complete=True`)
- Key natural-entry pins in `custom_integrations/EarthBound-Snes/`:
  `OnettDaybreak`, `TwosonEntry`, `HappyHappyEntry`, `PaulaRescued`,
  `ThreedEntry`, `JeffWintersStart`, `ThreedJeffRescued`, `ThreedGhosted1`,
  `LostUnderworldPreMagicant`, `ThreedPostLU`, `MagicantEntered`,
  `SeaOfEdenEntry`, `PostMagicantSaturn`, `SaturnTeleportReady`,
  `HasMeteoritePiece`, `UWGrinded53`, `PD2CaveArrived`, `CaveOfThePastEntry`,
  `GiygasApproach`, `GiygasDefeated`.
- Acceptance tests: `snes/earthbound/tests/test_ram.py` (offline) and
  `snes/earthbound/tests/test_opening_rom.py` (real-ROM power-on gate).

## Next Action

Verify continuous `WINTERS_JEFF_ROUTE` (`ThreedEntry -> ExitTunnelToGraveyard`)
and `Cold power-on -> ThreedEntry` (`--route threed --no-pins`), then run the
full continuous cold power-on **`--route m7 --no-pins`** verification into
`snes/earthbound/recordings/m7_clean_v1/` to promote EarthBound to **M7**; see
[plan.md](plan.md).
