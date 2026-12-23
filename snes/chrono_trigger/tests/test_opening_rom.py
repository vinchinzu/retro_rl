"""Real-ROM acceptance: natural-entry opening, then exact controller replay."""

import json

import pytest

from snes.chrono_trigger.bot import OPENING, ROM, Runner, load_rows
from snes.chrono_trigger.maps import exit_graph, geometry_path

pytestmark = [pytest.mark.rom]


@pytest.mark.rom_smoke
def test_power_on_clears_canyon_and_replays(tmp_path):
    if not ROM.is_file():
        pytest.skip("supply the US v1.0 ROM via chrono_trigger setup")
    # One uninterrupted predecessor chain; no checkpoint fixtures or restores.
    source = tmp_path / "opening"
    runner = Runner(output=source)
    assert runner.run([{**row, "pin": False} for row in OPENING])
    original = runner.state
    assert original.location == 0x1F1
    assert original.story == 12
    assert original.party == (0, 128, 128)
    assert 0xD6 in original.items
    assert original.exhibit_open and original.telepod_tested
    assert not original.candy_pending
    assert original.ready and original.control and not original.message
    assert 0 < original.hp < original.max_hp == 70
    assert original.mp == original.max_mp == 8
    assert original.gold == 509
    assert original.gate_battle_won
    assert original.last_battle_result == 0
    assert original.mode == "world" and not original.battle
    assert runner.state_loads == 0
    assert runner.frame < 40000
    # Dialogue confirmation must preserve the three default character names.
    assert runner.ram[0x2C23:0x2C35] == bytes.fromhex(
        "a2cbc8c7c800 acbacbc5be00 abcebcbcba00"
    )

    tape = load_rows(source / "inputs.json")
    replay = Runner(output=tmp_path / "replay")
    assert replay.run(tape)
    assert replay.frame == runner.frame
    assert replay.state == original
    assert replay.state_loads == 0
    assert replay.battle_events == runner.battle_events

    report = json.loads((source / "report.json").read_text())
    assert report["continuous_from_power_on"]
    assert report["mid_run_state_loads"] == report["ram_writes"] == 0
    assert not report["game_complete"]
    milestones = {r["id"]: r["snapshot"] for r in report["rows"]}
    assert milestones["MarleJoins"]["party"] == [0, 1, 128]
    assert not milestones["MarleJoins"]["exhibit_open"]
    assert milestones["ExhibitNews"]["exhibit_open"]
    assert milestones["CandyStop"]["candy_pending"]
    assert not milestones["CandyDone"]["candy_pending"]
    assert milestones["LuccaGreeting"]["story"] == 10
    assert milestones["LuccaGreeting"]["items"] == []
    assert not milestones["LuccaGreeting"]["telepod_tested"]
    assert milestones["TelepodLeft"]["telepod_tested"]
    assert milestones["MarleTelepod"]["story"] == 12
    assert milestones["MarleTelepod"]["location"] == 8
    assert milestones["MarleTelepod"]["items"] == []
    assert not milestones["FirstGate"]["gate_battle_won"]
    assert milestones["FirstAmbush"]["battle_phase"] == "command"
    assert milestones["FirstAmbush"]["hp"] == 70
    assert milestones["FirstBattle"]["gate_battle_won"]
    assert milestones["FirstBattle"]["gold"] == 436
    assert milestones["BridgeBattle"]["gold"] == 460
    assert milestones["LowerBattle"]["gold"] == 509
    assert len(milestones["BridgeAmbush"]["battlers"]) == 3
    assert len(milestones["LowerAmbush"]["battlers"]) == 4

    events = json.loads((source / "battles.json").read_text())
    assert {"starting", "command", "target", "resolving", "victory", "leaving"} <= {
        e["battle_phase"] for e in events
    }
    first_end = next(r["end_frame"] for r in report["rows"] if r["id"] == "FirstBattle")
    targets = {e["target_slot"] for e in events if e["battle_phase"] == "target" and e["frame"] < first_end}
    assert targets == {3, 4, 5}
    assert sum(e["battle_phase"] == "starting" for e in events) == 3
    battle_start = next(e for e in events if e["battle_phase"] == "command")
    assert [(b["slot"], b["identity"], b["hp"]) for b in battle_start["battlers"]] == [
        (0, 0, 70), (3, 12, 13), (4, 12, 13), (5, 12, 13),
    ]
    assert any(0 < e["hp"] < 70 and e["mode"] == "battle" for e in events)
    victory = next(e for e in events if e["battle_phase"] == "victory")
    assert all(b["hp"] == 0 for b in victory["battlers"] if b["slot"] >= 3)
    assert events[-1]["gate_battle_won"] and events[-1]["mode"] == "field"
    atlas = json.loads((source / "atlas.json").read_text())
    assert {2, 1, 0x1F0, 5, 0x1B7, 8, 0x71, 0x70, 0x1F1} <= {s["id"] for s in atlas["scenes"]}
    assert {(t["from"], t["to"]) for t in atlas["transitions"]} >= {
        (2, 1), (1, 0x1F0), (0x1F0, 5), (5, 0x1B7),
        (0x1B7, 5), (0x1B7, 8), (8, 0x71), (0x71, 0x70), (0x70, 0x1F1),
    }
    world = next(s for s in atlas["scenes"] if s["id"] == 0x1F0)
    assert any(t["destination"] == 5 and t["tile"] == [26, 14] for t in world["triggers"])

    graph = exit_graph(ROM.read_bytes())
    assert len(graph["locations"]) == 512
    assert sum(len(s["exits"]) for s in graph["locations"]) == 814
    assert geometry_path(graph, 2, 1) == [2, 1]
    assert graph["locations"][2]["exits"][0]["tile"] == [23, 13]


@pytest.mark.rom_smoke
def test_first_battle_defeat_stops_attack_row(tmp_path):
    if not ROM.is_file():
        pytest.skip("supply the US v1.0 ROM via chrono_trigger setup")
    ambush = next(i for i, row in enumerate(OPENING) if row["id"] == "FirstAmbush")
    runner = Runner(output=tmp_path / "defeat")
    rows = [{**row, "pin": False} for row in OPENING[:ambush + 1]] + [
        {"id": "ObserveDefeat", "kind": "wait", "frames": 1, "pin": False,
         "goal": {"battle_phase": "defeat", "last_battle_result": 1}, "timeout": 40000},
        {"id": "RejectDefeat", "kind": "battle", "pin": False,
         "goal": {"ready": True, "control": True}, "timeout": 120},
    ]
    assert not runner.run(rows)
    assert runner.rows[-1]["reason"] == "party_defeated"
    assert runner.state.battle and runner.state.hp == 0
    assert runner.state.last_battle_result == 1
    # Persistent field HP remains stale while the battle record reaches zero.
    assert runner.ram[0x2603] == 70
    assert not runner.state.gate_battle_won


@pytest.mark.rom_smoke
def test_field_control_and_zero_result_do_not_imply_victory(tmp_path):
    if not ROM.is_file():
        pytest.skip("supply the US v1.0 ROM via chrono_trigger setup")
    runner = Runner(output=tmp_path / "no_battle")
    assert not runner.run([
        {**OPENING[0], "pin": False},
        {"id": "RejectStaleResult", "kind": "battle", "pin": False,
         "goal": {"ready": True, "control": True}, "timeout": 48},
    ])
    assert runner.state.ready and runner.state.control
    assert runner.state.last_battle_result == 0
    assert runner.rows[-1]["reason"] == "timeout"


def test_power_on_full_route_reaches_credits_and_replays(tmp_path):
    """Natural entries from power-on through Lavos Core and credits, then exact replay."""
    if not ROM.is_file():
        pytest.skip("supply the US v1.0 ROM via chrono_trigger setup")
    from snes.chrono_trigger.route import ROUTE

    source = tmp_path / "route"
    runner = Runner(output=source)
    assert runner.run([{**row, "pin": False} for row in ROUTE])
    report = json.loads((source / "report.json").read_text())
    final = runner.state
    passed = {row["id"] for row in runner.rows if row["passed"]}
    assert len(runner.rows) == len(ROUTE)
    assert all(row["passed"] for row in runner.rows)
    assert runner.state_loads == 0
    assert report["continuous_from_power_on"] is True
    assert report["mid_run_state_loads"] == report["ram_writes"] == 0
    assert {"Yakra", "Trial", "PrisonWait", "DragonTank", "Gate2300", "Guardian",
            "RatPassword", "LavosRecording", "BikeKey", "ArrisOut", "Lab32East",
            "RoboJoins", "ZabieY", "FactoryShutdown", "RSeries", "RoboRecovery",
            "GasparStory4B", "LearnMagic", "MedinaGate", "BuyMelchior", "Heckran",
            "TruceRestPostHeckran", "TelepodToEoT", "Truce600Gate", "GetJerky",
            "GiveJerky", "ZenanFightStart", "Zombor", "ZenanExit",
            "DenShelter", "CaveOfMasamune", "MasaMuneAndBlade", "GetHeroMedal",
            "GetHilt", "MelchiorTalk", "PrehistWorld", "PartySoupMash",
            "DreamstoneMorning", "HutAyla", "ForestKino", "DropHole14",
            "RepShelter", "Nizbel", "ForgeWait", "FrogJoins", "MagicCaveOpen",
            "MagicCaveOut", "MagusSettle", "SlashBoss", "FleaBoss", "OzzieBoss",
            "MagusBoss", "Nizbel2Boss", "BlackTyranoBoss", "EpochTo12000BC",
            "BeastsNest_MudImp", "GigaGaiaBoss", "DaltonBoss", "OP_ElevWaves",
            "GolemTwinsBoss", "OP_LavosLoss", "LastVillageWake", "BB_DaltonPlus",
            "EpochOmenRise", "RestFinal", "EpochCrashLavos", "LavosInnerBoss",
            "LavosCoreBoss", "End_Credits"} <= passed
    assert final.story == 0xD4 and final.location == 0x56
    assert final.party == (1, 129, 129)  # Marle solo during credits
    assert final.ready and not final.control and not final.message and not final.battle
    assert final.hp > 0
    assert 0xD7 in final.items  # the Gate Key recovered after Nizbel
    assert 0xD5 in final.items and 0xD4 not in final.items  # Seed exchanged for Bike Key
    assert 0xCD in final.items  # Power Tab from Guardia Castle 600 AD chef
    assert 0xB3 in final.items  # Hero Medal from Tata
    assert runner.ram[0x100EC] & 0x40  # rat caught; password actually learned
    assert runner.ram[0x100A4] & 0xE0 == 0xE0  # all three L+R+A switches opened
    assert runner.ram[0x100A6] & 0x01  # 600 AD pillar unlocked via Telepod Exhibit
    assert runner.ram[0x10154] & 8  # race attempt opened the foot crossing
    assert runner.ram[0x101D0] & 3 == 3  # Zabie password and shutdown escape
    milestones = {row["id"]: row["snapshot"] for row in runner.rows}
    assert milestones["Yakra"]["location"] == 0x078
    assert milestones["Yakra"]["story"] == 0x1B
    assert milestones["DragonTank"]["location"] == 0x1E9
    assert milestones["DragonTank"]["story"] == 0x2E
    assert milestones["Guardian"]["location"] == 0x158
    assert milestones["Guardian"]["story"] == 0x35  # unchanged by the win
    assert milestones["ArrisOut"]["story"] == 0x37
    assert milestones["RoboJoins"]["party"] == (0, 3, 2)
    assert milestones["ProtoRest"]["hp"] == milestones["ProtoRest"]["max_hp"]
    assert milestones["ProtoRest"]["mp"] == milestones["ProtoRest"]["max_mp"]
    assert milestones["FactoryShutdown"]["story"] == 0x3F
    assert milestones["RSeries"]["story"] == 0x42
    assert milestones["RoboRecovery"]["story"] == 0x48
    assert milestones["LearnMagic"]["story"] == 0x4D
    assert milestones["Heckran"]["story"] == 0x51
    assert milestones["GiveJerky"]["story"] == 0x57
    assert milestones["Zombor"]["story"] == 0x5A
    assert milestones["MasaMuneAndBlade"]["story"] == 0x60
    assert milestones["PrehistWorld"]["story"] == 0x6F
    assert milestones["PartySoupMash"]["story"] == 0x72
    assert milestones["DreamstoneMorning"]["story"] == 0x75
    assert milestones["HutAyla"]["story"] == 0x78
    assert milestones["HutAyla"]["party"] == (0, 5, 1)
    assert milestones["Nizbel"]["story"] == 0x7C
    assert milestones["ForgeWait"]["story"] == 0x81
    assert milestones["FrogJoins"]["story"] == 0x84
    assert milestones["FrogJoins"]["party"] == (0, 4, 1)
    assert milestones["MagicCaveOpen"]["story"] == 0x87
    assert milestones["MagusSettle"]["location"] == 0xA6
    assert milestones["MagusSettle"]["story"] == 0x88
    assert milestones["MagusSettle"]["party"] == (0, 4, 1)
    assert milestones["SlashBoss"]["location"] == 0xA9
    assert milestones["SlashBoss"]["story"] == 0x88
    assert milestones["FleaBoss"]["location"] == 0xAD
    assert milestones["FleaBoss"]["story"] == 0x88
    assert milestones["OzzieBoss"]["location"] == 0xAE
    assert milestones["OzzieBoss"]["story"] == 0x89
    assert milestones["MagusBoss"]["location"] == 0x10F
    assert milestones["MagusBoss"]["story"] == 0x8A
    assert milestones["Nizbel2Boss"]["location"] == 0x12E
    assert milestones["Nizbel2Boss"]["story"] == 0x98
    assert milestones["BlackTyranoBoss"]["location"] == 0x1F3
    assert milestones["BlackTyranoBoss"]["story"] == 0x99
    assert milestones["EpochTo12000BC"]["location"] == 0x1F4
    assert milestones["EpochTo12000BC"]["story"] == 0xAE
    assert milestones["BeastsNest_MudImp"]["location"] == 0x1F4
    assert milestones["BeastsNest_MudImp"]["story"] == 0xB4
    assert milestones["GigaGaiaBoss"]["location"] == 0x17E
    assert milestones["GigaGaiaBoss"]["story"] == 0xBA
    assert milestones["DaltonBoss"]["location"] == 0x14E
    assert milestones["DaltonBoss"]["story"] == 0xBD
    assert milestones["OP_ElevWaves"]["location"] == 0x1A2
    assert milestones["OP_ElevWaves"]["story"] == 0xC6
    assert milestones["GolemTwinsBoss"]["location"] == 0x19E
    assert milestones["GolemTwinsBoss"]["story"] == 0xC9
    assert milestones["OP_LavosLoss"]["location"] == 0x1A7
    assert milestones["OP_LavosLoss"]["story"] == 0xC9
    assert milestones["LastVillageWake"]["location"] == 0x1A9
    assert milestones["LastVillageWake"]["story"] == 0xCD
    assert milestones["BB_DaltonPlus"]["location"] == 0x16B
    assert milestones["BB_DaltonPlus"]["story"] == 0xCF
    assert milestones["EpochOmenRise"]["location"] == 0x1F6
    assert milestones["EpochOmenRise"]["story"] == 0xD4
    assert milestones["RestFinal"]["location"] == 0x1F6
    assert milestones["RestFinal"]["story"] == 0xD4
    assert milestones["EpochCrashLavos"]["location"] == 0x1DA
    assert milestones["EpochCrashLavos"]["story"] == 0xD4
    assert milestones["LavosInnerBoss"]["location"] == 0x1DF
    assert milestones["LavosInnerBoss"]["story"] == 0xD4
    assert milestones["LavosCoreBoss"]["location"] == 0x54
    assert milestones["LavosCoreBoss"]["story"] == 0xD4
    assert milestones["End_Credits"]["location"] == 0x56
    assert milestones["End_Credits"]["story"] == 0xD4
    victories = [e for e in runner.battle_events if e["battle_phase"] == "victory"]
    def defeated_all(ids):
        return any(
            all(any(b["identity"] == i and b["slot"] >= 3 and b["hp"] == 0 for b in e["battlers"])
                for i in ids)
            for e in victories
        )
    assert defeated_all((0x90,))  # Yakra
    assert defeated_all((0x93, 0xAD, 0x94))  # Dragon Tank
    assert defeated_all((0xD4, 0xCF))  # Guardian + Bits
    assert any(len(robots := [b for b in e["battlers"] if b["slot"] >= 3 and b["identity"] == 0xF8]) == 6
               and all(b["hp"] == 0 for b in robots) for e in victories)  # R-Series
    assert defeated_all((0xA9,))  # Heckran
    assert defeated_all((0xB3, 0xB4))  # Zombor
    assert defeated_all((0x99,))  # Masa & Mune
    assert defeated_all((0x9B,))  # Nizbel
    assert defeated_all((0x9D,)) and defeated_all((0x9E,))  # Slash
    assert defeated_all((0x9F,))  # Flea
    assert defeated_all((0xA7,))  # Ozzie
    assert defeated_all((0xF9,))  # Magus
    assert defeated_all((0x9C,))  # Nizbel II
    assert defeated_all((0xBC, 0x9A))  # Black Tyrano + Azala
    assert defeated_all((0x7E, 0x7F, 0x0F))  # Mud Imp + Beasts
    assert defeated_all((0xD1, 0xD2, 0xD3))  # Giga Gaia
    assert defeated_all((0xA1,))  # Dalton
    assert any(len(golems := [b for b in e["battlers"] if b["slot"] >= 3 and b["identity"] == 0x95]) == 2
               and all(b["hp"] == 0 for b in golems) for e in victories)  # Golem Twins
    assert defeated_all((0xA2,))  # Dalton Plus / Golem Overlord battle
    assert defeated_all((0xCD, 0xCC, 0xCB))  # Lavos Inner
    assert defeated_all((0xCE, 0xED, 0xEF))  # Lavos Core
    # Healing/menu recovery can pause enemy damage longer than the escape timer.
    # Mandatory bosses must keep fighting through that pause.
    for boss in ("Yakra", "DragonTank", "Guardian", "RSeries", "Heckran", "Zombor",
                 "MasaMuneAndBlade", "Nizbel", "SlashBoss", "FleaBoss", "OzzieBoss",
                 "MagusBoss", "Nizbel2Boss", "BlackTyranoBoss", "GigaGaiaBoss",
                 "DaltonBoss", "GolemTwinsBoss", "BB_DaltonPlus", "LavosInnerBoss",
                 "LavosCoreBoss"):
        index = next(i for i, row in enumerate(runner.rows) if row["id"] == boss)
        start, end = runner.rows[index - 1]["end_frame"], runner.rows[index]["end_frame"]
        assert not any(start <= p["frame"] < end and p["pick"][0] == "flee" for p in runner.picks)
    # Steel Saber or better, Gold Helm (0x80), and Gold Suit (0x61) equipped on Crono;
    # Masamune (0x3D) equipped on Frog.
    assert runner.ram[0x2600 + 0x29] >= 0x03
    assert runner.ram[0x2600 + 0x27] >= 0x80
    assert runner.ram[0x2600 + 0x28] >= 0x61
    assert runner.ram[0x2600 + 4 * 0x50 + 0x29] == 0x3D
    # M2/M7 terminal completion verification.
    assert runner.completion.lavos_core_won
    assert runner.completion.game_complete
    assert final.ending_variant == 2
    assert not final.bad_ending
    assert final.credits_active
    assert (runner.completion.lavos_core_won_frame
            < runner.completion.credits_start_frame
            < runner.completion.game_complete_frame)
    assert runner.frame < 2700000

    replay = Runner(output=tmp_path / "replay")
    assert replay.run(load_rows(source / "inputs.json"))
    assert replay.frame == runner.frame
    assert replay.state == final
    assert replay.battle_events == runner.battle_events
    assert replay.completion.lavos_core_won_frame == runner.completion.lavos_core_won_frame
    assert replay.completion.credits_start_frame == runner.completion.credits_start_frame
    assert replay.completion.game_complete_frame == runner.completion.game_complete_frame
