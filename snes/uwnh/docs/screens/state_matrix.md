# UWNH Canonical State Matrix

Use named published states only. Avoid anonymous scratch states.

Capture workflow:

```bash
./scripts/record.sh Start PortMenu_Lisbon \
--note 'Open the Lisbon port menu and save from the stable top-level menu.'
```

| State | Level | Status | Purpose |
| --- | --- | --- | --- |
| `Start` | 0 | Present | João in Lisbon on the first movable town screen; promoted from a verified `QuickSave` anchor |
| `Lisbon_Dock_0600` | 3 | Present | Outdoor Lisbon dock anchor at `6:00 AM` on `May 22`; promoted from the current `QuickSave` for stable post-rest / pre-sailing work |
| `Lisbon_Dock_0600_SelectMenu` | 3 | Present | SELECT-opened field/system menu from the Lisbon dock anchor; shows `Save / Load / Options / Port / End game` |
| `Lisbon_Dock_0600_AfterFieldSave` | 3 | Present | Post-save return-to-dock anchor after `SELECT -> Save -> confirm`; verified against `SRA` block diffs |
| `Lisbon_Dock_0600_HighGold` | 3 | Present | `Lisbon_Dock_0600` cloned with patched gold for shipyard and economy tests |
| `Lisbon_Dock_HighGold_HarborMenu` | 3 | Present | High-gold dock branch routed through the harbor helper into the `Sail / Supply / Moor` menu; stable harbor entry anchor from the latest dock area |
| `PortMenu_Lisbon` | 0 | Present | Top-level port menu for cursor and menu-depth discovery |
| `Market_Lisbon_Buy` | 0 | Present | Market buy screen for goods, quantity, and gold discovery |
| `Dialogue_Lisbon` | 0 | Present | Generic dialogue box for text and input-lock discovery |
| `WorldMap_Near_Lisbon` | 0 | Present | Ship at sea near Lisbon for world-vs-port detection |
| `WorldMap_Near_Lisbon_SelectOverlay` | 4 | Present | SELECT-opened field/system menu while sailing; same `Save / Load / Options / Port / End game` overlay is available at sea |
| `WorldMap_Near_Lisbon_StartOverlayLong` | 4 | Present | START-opened zoomed-out world-map overlay after a long settle; reusable anchor for minimap crop work |
| `WorldMap_Sailed_North_Full` | 4 | Present | Northbound autosail end state — ship stalled at NW France (Brittany) coastline after 7200 frames of held-N helm from `WorldMap_Near_Lisbon` |
| `WorldMap_Bay_of_Biscay` | 4 | Present | Deep inside Bay of Biscay (Jun 13 in-game), obtained by holding E from `WorldMap_Sailed_North_Full` for 3000 frames; French port icon visible NE of ship |
| `sail_to_athens` | 4 | Present | Athens outdoor dock anchor at `5:00 AM`; useful for harbor-entry discovery and Athens→Istanbul corridor setup |
| `athens_buy_art` | 4 | Present | Istanbul outdoor anchor at `8:00 AM` despite the filename; useful for Istanbul harbor + market-entry discovery |
| `sail_to_athens_and_sell` | 4 | Present | Athens harbor `Sail / Supply` anchor after the Istanbul→Athens run and sellback; already loaded with departure supplies |
| `sail_to_genoa` | 4 | Present | Genoa port-overview anchor after the recorded Athens→Genoa sailing run; useful as the arrival side of the new sailing-corridor fixture |
| `Harbor_Lisbon_Supply` | 0 | Present | Harbor supply submenu for supplies and submenu detection |
| `Harbor_Lisbon_Supply_65535Gold` | 3 | Present | Canonical harbor supply prompt cloned with patched gold; validated anchor for high-gold supply-spend tests |
| `Bank_Lisbon_Menu` | 3 | Present | Lisbon bank static-choice menu with `Deposit / Withdraw / Borrow / Repay` |
| `Bank_Lisbon_DepositPrompt` | 3 | Present | Bank deposit amount prompt published from the bank menu through the clerk dialogue |
| `Bank_Lisbon_BorrowPrompt` | 3 | Present | Bank borrow amount prompt published from the bank menu through the clerk dialogue |
| `Bar_Lisbon_Hire` | 3 | Present | Bar hire-sailor quantity prompt captured from a later Lisbon branch to avoid canned intro dialogue |
| `Inn_Lisbon_Menu` | 3 | Present | Inn checkout confirmation prompt captured from a later Lisbon branch; useful for default rest automation |
| `Inn_Lisbon_SaveMenu` | 3 | Present | Inn rest/save choice prompt from the Lisbon branch; preserved as a comparison anchor for the non-committing inn save flow |
| `Guild_Lisbon_Menu` | 3 | Present | Lisbon guild branch anchor with a stable prompt/menu for guild-route exploration |
| `Guild_Bordeaux_DiscoveryPayout` | 3 | Present | Bordeaux guild payout dialogue after reporting a discovery; preserved from the current `QuickSave` branch before it gets overwritten |
| `Bordeaux_Town_AfterDiscoveryPayout` | 3 | Present | Bordeaux outdoor town branch after closing the guild payout dialogue with `B`; stable follow-up anchor for post-report fame checks |
| `Character_Bordeaux_Fame` | 3 | Present | Bordeaux character fame/friendship page reached from the post-report town branch; used to validate adventure fame against the visible UI |
| `Shipyard_Lisbon_Menu` | 3 | Present | Lisbon shipyard static-choice menu with `New Ship / Used Ship / Repair / Sell / Remodel / Invest` |
| `Shipyard_Lisbon_NewShipPrompt` | 3 | Present | Shipyard new-ship list published from the shipyard dialogue gate |
| `Shipyard_Lisbon_NewShipPrompt_UsableCash65535` | 3 | Present | Shipyard new-ship list with patched `65535` visible gold and usable cash for manual larger-ship purchases |
| `Shipyard_Lisbon_AfterBigShip` | 3 | Present | Shipyard main menu after manually buying a second ship (`NZ`) and returning from the purchase/remodel flow; useful fleet-slot mapping anchor |
| `AfterBigShip_Working` | 3 | Present | Lisbon market Rock Salt quantity prompt saved after heavy buy/sell perturbation; current working anchor for live price-index capture at `97%` |
| `Shipyard_Lisbon_UsedShipPrompt` | 3 | Present | Shipyard used-ship list published from the shipyard dialogue gate |
| `Shipyard_Lisbon_UsedShipPrompt_UsableCash65535` | 3 | Present | Shipyard used-ship list with patched `65535` visible gold and usable cash for manual hull-upgrade experiments |
| `pick_up_ship` | 4 | Present | Dialogue state in port 53 (Ceuta/Algiers area) - starting anchor for sail_to_lisbon recording |
| `lisbon_meet_king` | 4 | Present | Lisbon port overview after sailing from pick_up_ship; used for X menu castle entry discovery |
| `in_castle` | 4 | Present | Lisbon castle interior after X menu navigation; king meeting and mission dialogue state |
| `Joao_Character_Page` | 4 | Present | X menu Character Info page reached from lisbon_meet_king via X→RIGHT→A; shows crew list |
| `Joao_Stats_Page` | 4 | Present | João's detailed character stats page; shows fame (13/340), level (1/10), skills (72, 100, 82, 91, 67, 97) |
| `Fleet_Info_Page` | 4 | Present | X menu Fleet Info page reached via X→UP→A; fleet/ship management menu |
| `Fleet_Details_Page` | 4 | Present | Fleet details view showing ship statistics and roster |
| `Shipyard_Lisbon_Repair` | 3 | Present | Shipyard repair ship-selection prompt |
| `Shipyard_Lisbon_Remodel` | 3 | Present | Shipyard remodel submenu with `Figurehead / Guns / Load Capacity / Rename` |
| `Market_Seville_SellQuantity` | 3 | Present | Seville market sell quantity prompt published from the recorded sell route |
| `Market_Seville_PriceList_UsableCash65535` | 3 | Present | Seville market price list with patched `65535` visible gold and usable cash for buy-side price-index capture |
| `Market_Seville_FishQuantity_UsableCash65535` | 3 | Present | Seville fish-buy quantity prompt with patched `65535` visible gold and usable cash for quantity and volume sweeps |
| `Market_Seville_SellQuantity_UsableCash65535` | 3 | Present | Seville sell quantity prompt with patched `65535` visible gold and usable cash while preserving the recorded sell-route cargo |
| `Market_Seville_AfterPorcelainSell` | 3 | Present | Deterministic post-sell Seville market dialogue after selling one lot of porcelain |
| `Battle_Test` | 0+ | Optional | Reserve name for early battle bootstrap once combat is reachable |

## Capture Notes

Add one short line per state once it exists:

- location
- what should be visible
- which menu entry or dialogue branch is active
- why the state belongs in the canonical set

Current `Start` notes:

- João is outdoors in Lisbon at `10:00 AM` on `May 17`
- town navigation is live; this is the first controllable screen after the intro
- `Start.state` is the canonical anchor
- `Start_Test.state` is the backup copy for recovery/testing
- `Start_Working_Lisbon.state` preserves the later Lisbon-night branch used for menu probing
- `Lisbon_Dock_0600.state` is the promoted `QuickSave` branch at the outdoor Lisbon dock at `6:00 AM` on `May 22`
- `Lisbon_Dock_0600_SelectMenu.state` is the verified SELECT system menu from the dock branch with visible `Save / Load / Options / Port / End game`
- `Lisbon_Dock_0600_AfterFieldSave.state` is the post-confirm dock branch after a real field save; its `SRA` block differs from `Lisbon_Dock_0600.state`
- `Lisbon_Dock_0600_HighGold.state` is the same dock branch with gold patched to `65535` for expensive route testing
- `Lisbon_Dock_HighGold_HarborMenu.state` is the stable `Sail / Supply / Moor` menu reached from the latest dock branch through the harbor helper dialogue
- `QuickSave_Seville.state` preserves the newer Seville harbor branch without changing the canonical anchor
- `Start_Working_Seville.state` promotes the Seville harbor branch into a named replay anchor
- `PortMenu_Seville.state` is the replay-published top-level port menu from the Seville anchor
- `Market_Seville_Buy.state` currently loads to the Seville market interior, not yet to a commodity buy list
- `Market_Seville_Desk.state` is the stable Seville market desk anchor at `8:00 AM` on `May 22`
- `Menu_Seville_Market.state` is the replay-published trader menu reached from the desk anchor
- `Market_Seville_GoodsPanel.state` is the post-tax dialogue goods panel with visible counters
- `Market_Seville_PriceList.state` is the full Seville goods-price list used for economy probing
- `Market_Seville_PriceList_UsableCash65535.state` is the preferred buy-side recording anchor for price-index work because both the visible gold field and the overlapping usable-cash bytes are patched to `65535`
- `Market_Seville_FishConfirm.state` and `Market_Seville_FishQuantity.state` preserve the deterministic fish-buy route
- `Market_Seville_FishQuantity_UsableCash65535.state` is the same quantity prompt with both money fields patched to `65535` for high-volume buy captures
- `Market_Seville_AfterFishBuy.state` is the replay-published post-purchase goods panel with gold reduced from `36` to `14`
- `Market_Seville_SellQuantity_UsableCash65535.state` is the preferred sell-side recording anchor because it preserves the known porcelain cargo while removing the cash ceiling
- `Dialogue_Seville_MarketHelper.state` is a replay-published helper dialogue branch from the Seville market interior
- `AfterBuy_Seville_Port.state` is a replay-published Seville port-return anchor reached from the market interior exit macro
- `Harbor_Lisbon_Supply_65535Gold.state` is the patched canonical supply prompt that spends correctly from a high-gold branch
- `Bank_Lisbon_Menu.state` is the Lisbon bank menu anchor with four stable options that can be extracted with `scripts/extract_static_menu.py`
- `Bank_Lisbon_DepositPrompt.state` and `Bank_Lisbon_BorrowPrompt.state` are bank amount prompts promoted via `scripts/transition_probe.py --publish-state`
- `Bar_Lisbon_Hire.state` is a Lisbon bar hire prompt where increasing once and pressing A hires 10 sailors
- `Inn_Lisbon_Menu.state` is an inn checkout prompt where pressing A accepts the default 8:00 AM checkout and enters a nap screen
- `Inn_Lisbon_SaveMenu.state` is the pre-choice inn Rest/Save prompt with `menu_indicator=0x50`; useful for comparison against the verified SELECT-based field save
- `Guild_Lisbon_Menu.state` is the Lisbon guild prompt/menu anchor where pressing A enters dialogue
- `Guild_Bordeaux_DiscoveryPayout.state` preserves the current Bordeaux discovery-report payout branch that previously only lived in `QuickSave.state`
- `Bordeaux_Town_AfterDiscoveryPayout.state` is the stable outdoor Bordeaux anchor reached by dismissing that payout and backing out of the guild
- `Character_Bordeaux_Fame.state` is the promoted Bordeaux fame/friendship page showing the post-report values `3355 / 9 / 280`
- `Shipyard_Lisbon_Menu.state` is the Lisbon shipyard menu anchor and the source for the extracted ship list / repair / remodel branches
- `Shipyard_Lisbon_NewShipPrompt.state` and `Shipyard_Lisbon_UsedShipPrompt.state` are published ship-list submenus behind the shipyard dialogue gates
- `Shipyard_Lisbon_NewShipPrompt_UsableCash65535.state` and `Shipyard_Lisbon_UsedShipPrompt_UsableCash65535.state` keep those ship-list prompts but patch both the visible gold field and the overlapping usable-cash bytes to `65535`, so they are the right starting points for manual “buy a bigger ship, then record” work
- `Shipyard_Lisbon_AfterBigShip.state` is the first post-purchase shipyard anchor with a second ship visible in live RAM; it is the current best state for mapping fleet slots, ship names, and hold-allocation fields
- `AfterBigShip_Working.state` is the current Lisbon Rock Salt quantity-prompt anchor after the Carrack purchase plus repeated Rock Salt buys and a 3-lot sellback; the live market icon is now `97%`, so this state is useful for post-perturbation rate tracking rather than as the old `110%` price-list baseline
- `Shipyard_Lisbon_Repair.state` and `Shipyard_Lisbon_Remodel.state` are reusable shipyard submenus for repair/outfitting work
- `Market_Seville_SellQuantity.state` is the recorded sell quantity prompt replay-published from `tasks/sell_goods.json`
- `Market_Seville_AfterPorcelainSell.state` is the deterministic post-sell helper dialogue after selling one lot of porcelain from the Seville market branch
- `WorldMap_Near_Lisbon_SelectOverlay.state` confirms the SELECT system menu is reachable during sailing too
- `WorldMap_Near_Lisbon_StartOverlayLong.state` is the settled START minimap overlay used for crop extraction and map-position work
- `sail_to_athens.state` is an Athens dock anchor at `5:00 AM`; discovery sweeps found a short `RIGHT` + `UP` harbor entry branch and a later-right `UP` closed-building dialogue
- `athens_buy_art.state` is actually an Istanbul outdoor anchor at `8:00 AM`, not an Athens market state; discovery sweeps found both the harbor helper branch and the Istanbul head-trader market branch
- `sail_to_athens_and_sell.state` is the useful Athens follow-up anchor: it lands on the harbor `Sail / Supply` menu with `food=40` and `water=40`, so autoplay can skip auto-supply and go straight to departure
- `sail_to_genoa.state` is the post-route Genoa port overview captured by `tasks/sail_to_genoa_task.json`; it is the published arrival anchor for the recorded Mediterranean corridor

Recording note:

- use `./scripts/record.sh FROM_STATE SAVE_NAME --note '...'`
- use `./scripts/record.sh --task ACTION FROM_STATE SAVE_STATE` to record a replayable task trace into `tasks/ACTION.json`
- use `./scripts/record.sh --anchor after-big-ship SAVE_NAME` to start from the post-purchase shipyard anchor, or `./scripts/record.sh --anchor after-big-ship-working SAVE_NAME` to start from the current `AfterBigShip_Working` anchor
- use `uv run python scripts/extract_static_menu.py --state <menu> --label <label> --options <n> --option-names ... --publish-prefix <prefix>` for reusable static-choice menus
- use `uv run python scripts/transition_probe.py --state <anchor> --sequence <macro> --publish-state <name>` to promote a prompt behind a dialogue gate
- env fallbacks still work: `FROM_STATE=... SAVE_NAME=... NOTE=... ./scripts/record.sh`
- `record.sh` and task recording both disable `F5/F7/F8`; use `F6` for the intended named capture/finalize action
- default source is `Start`
- default controller mapping uses the working SNES positional face-button setup for UWNH
- task traces now store `input_metadata.mapping`, so the effective face-button semantics are recoverable after the fact instead of guessed from the labels alone
- set `RETRO_PAD_SWAP_AB=0 RETRO_PAD_SWAP_XY=0` only if you want raw Xbox-label face-button semantics
