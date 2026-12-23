"""The campaign Composer: beats, segments, characters, and the one runner.

A protagonist is data. ``characters/<name>.py`` supplies a ``Character``: a boot
profile plus ordered ``Segment``s, each a list of ``CampaignBeat``s built from
the port-agnostic tasks in this package. Everything below is shared by all six
protagonists and must not mention one by name.

Runs are Clean: ``run_beats`` never writes RAM or loads a state. Checkpoints are
written for iteration, and starting from one is the caller's explicit choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from retro_harness.protocol import Task, TaskStatus, WorldState

from .harbor_entry import HarborDepartTask
from .nav_primitives import IDLE
from .port_actions import BarTask, GuildTask, InnRestTask, ShipyardTask
from .sea_nav_tasks import WorldMapRouteTask
from .story_tasks import BootNewGameTask, BootProfile, CutsceneBuildingVisitTask, WaitForDaytimeTask
from .trade_corridor import MarketTradeTask
from .uwnh_screens import Screen, describe_screen, detect_screen
from .uwnh_state import read_dialog_text, read_flagship_crew, read_state

#: ``(story_chapter, story_stage)``; every protagonist's plot advances this pair.
StoryPoint = tuple[int, int]


@dataclass(frozen=True)
class CampaignBeat:
    """One named milestone.

    ``story`` is the story point that must hold once the beat succeeds. Give it
    to every beat that advances the plot, so a scene that never fired stops the
    run at that beat instead of thousands of frames later.
    """

    id: str
    description: str
    task: Task
    story: StoryPoint | None = None
    #: Given live RAM, True when there is nothing left to do here, e.g. another try
    #: at a random event that already happened.
    skip_if: Callable[[object], bool] | None = None


@dataclass(frozen=True)
class Segment:
    """A run of beats that starts in a known story situation."""

    id: str
    description: str
    build: Callable[[], list[CampaignBeat]]
    #: Story point the segment expects; ``None`` for power-on.
    entry: StoryPoint | None = None
    #: Cleared live from its real predecessor state (not from a hand-made pin).
    verified: bool = False


@dataclass(frozen=True)
class Character:
    """Everything the campaign needs to know about one protagonist."""

    id: str
    name: str
    boot: BootProfile
    segments: tuple[Segment, ...]

    def segment(self, segment_id: str) -> Segment:
        for seg in self.segments:
            if seg.id == segment_id:
                return seg
        raise KeyError(f"{self.id} has no segment {segment_id!r}; known: {[s.id for s in self.segments]}")

    def slice(self, first: str | None = None, last: str | None = None) -> tuple[Segment, ...]:
        """Contiguous segments ``first..last`` (inclusive; ``None`` = open end)."""
        ids = [s.id for s in self.segments]
        lo = ids.index(self.segment(first).id) if first else 0
        hi = ids.index(self.segment(last).id) if last else len(ids) - 1
        if hi < lo:
            raise ValueError(f"segment {last!r} comes before {first!r}")
        return self.segments[lo : hi + 1]


# -- Shared beat builders ---------------------------------------------------


def boot_beat(profile: BootProfile) -> CampaignBeat:
    return CampaignBeat("boot", f"Power-on -> new game as {profile.character}", BootNewGameTask(profile))


def visit(beat_id: str, building: str, description: str, *, story: StoryPoint | None = None, **kwargs) -> CampaignBeat:
    """Walk into ``building`` and play whatever story scene waits there."""
    return CampaignBeat(beat_id, description, CutsceneBuildingVisitTask(building, **kwargs), story)


def wait_day(beat_id: str, *, min_hour: int = 6, max_hour: int = 18, skip_if=None, **kwargs) -> CampaignBeat:
    return CampaignBeat(beat_id, "Wait for daytime", WaitForDaytimeTask(min_hour=min_hour, max_hour=max_hour, **kwargs), skip_if=skip_if)


def depart(beat_id: str, **kwargs) -> CampaignBeat:
    return CampaignBeat(beat_id, "Supply & cast off", HarborDepartTask(**kwargs))


def sail(beat_id: str, port: str, story: StoryPoint | None = None, **kwargs) -> CampaignBeat:
    return CampaignBeat(beat_id, f"Sail & dock at {port}", WorldMapRouteTask(port, require_port_entry=True, **kwargs), story)


def repair(beat_id: str) -> list[CampaignBeat]:
    """Mend the flagship. Storms sink a hull that battles or earlier storms wore down."""
    return [
        wait_day(f"{beat_id}_open", min_hour=9, max_hour=16),
        CampaignBeat(beat_id, "Shipyard: repair the flagship", ShipyardTask(action="repair")),
    ]


def hire_crew(beat_id: str, up_to: int, *, only_below: int | None = None) -> list[CampaignBeat]:
    """Hire toward a crew of ``up_to``, or do nothing while there are ``only_below`` hands left.

    Weeks at sea (the Cape against the wind) cost lives; with a handful of hands the ship crawls.
    """
    skip = None if only_below is None else (lambda ram: (read_flagship_crew(ram) or 0) >= only_below)
    return [
        # Bars are shut in the early morning.
        wait_day(f"{beat_id}_open", min_hour=10, max_hour=23, skip_if=skip),
        CampaignBeat(beat_id, "Bar: hire sailors", BarTask(action="recruit", up_to=up_to), skip_if=skip),
    ]


def ocean_voyage(
    hops: Iterable[str],
    *,
    tag: str,
    supply_all: bool = True,
    min_food: int = 250,
    min_water: int = 250,
    route_timeout_frames: int = 40000,
    battle_mode: str = "flee",
    refit: bool = False,
) -> list[CampaignBeat]:
    """Depart/sail beats through each port in ``hops``.

    ``refit`` mends the hull at each one and replaces a crew that has died off.
    """
    beats: list[CampaignBeat] = []
    for hop in hops:
        slug = hop.lower().replace(" ", "_")
        beats += [
            depart(f"{tag}_depart_to_{slug}", min_food=min_food, min_water=min_water, supply_all=supply_all),
            sail(f"{tag}_sail_{slug}", hop, route_timeout_frames=route_timeout_frames, battle_mode=battle_mode),
        ]
        if refit:
            beats += repair(f"{tag}_repair_{slug}")
            beats += hire_crew(f"{tag}_hire_{slug}", 150, only_below=100)
    return beats


def collector_report(tag: str, port: str) -> list[CampaignBeat]:
    """Report discoveries to the collector whose mansion is in ``port``."""
    return [
        CampaignBeat(f"{tag}_rest_{port}", f"Rest in {port} if the collector is closed", InnRestTask(target_hour=10, only_if_closed=True)),
        CampaignBeat(f"{tag}_report_{port}", f"Contract & report discoveries in {port}", GuildTask(building="mansion", action="report_discovery")),
    ]


def trade_loop(
    port_a: str,
    good_a: int | str,
    port_b: str,
    good_b: int | str,
    *,
    tag: str = "",
    cycles: int = 1,
    buy_quantity: int | None = None,
    reserve_gold: int = 300,
    reserve_holds: int = 20,
    min_food: int = 120,
    min_water: int = 120,
    sell_final: bool = True,
) -> list[CampaignBeat]:
    """Two-port trade loop starting (and ending) in ``port_a``."""
    prefix = f"{tag}_" if tag else ""

    def leg(ctag: str, port: str, good: int | str, other: str, sell: bool) -> list[CampaignBeat]:
        return [
            CampaignBeat(f"{ctag}{port}_rest", f"Rest in {port} if market closed", InnRestTask(target_hour=8, only_if_closed=True)),
            CampaignBeat(
                f"{ctag}{port}_trade",
                f"Market in {port}: buy {good}",
                MarketTradeTask(sell_all=sell, buy_good=good, buy_quantity=buy_quantity, reserve_gold=reserve_gold, reserve_holds=reserve_holds),
            ),
            depart(f"{ctag}{port}_depart", min_food=min_food, min_water=min_water),
            sail(f"{ctag}sail_{other}", other),
        ]

    beats: list[CampaignBeat] = []
    for cycle in range(cycles):
        ctag = f"{prefix}c{cycle + 1}_" if cycles > 1 else prefix
        beats += leg(ctag, port_a, good_a, port_b, cycle > 0) + leg(ctag, port_b, good_b, port_a, True)
    if sell_final:
        beats += [
            CampaignBeat(f"{prefix}{port_a}_final_rest", f"Rest in {port_a} if market closed", InnRestTask(target_hour=8, only_if_closed=True)),
            CampaignBeat(f"{prefix}{port_a}_final_sell", f"Sell all cargo in {port_a}", MarketTradeTask(sell_all=True)),
        ]
    return beats


# -- Runner -----------------------------------------------------------------


@dataclass(frozen=True)
class BeatResult:
    beat: CampaignBeat
    ok: bool
    frames: int
    total_frames: int
    reason: str
    summary: str


def story_point(ram) -> StoryPoint:
    state = read_state(ram)
    return (state.story_chapter or 0, state.story_stage or 0)


def summarize(ram) -> str:
    st = read_state(ram)
    chapter, stage = story_point(ram)
    return (
        f"ch={chapter}.{stage} {st.year}-{st.month or 0:02d}-{st.day or 0:02d} {st.time_hour or 0:02d}:{st.time_minute or 0:02d} "
        f"port={st.port_rom_index} town=({st.town_x},{st.town_y}) sea=({st.world_x},{st.world_y}) "
        f"gold={st.gold} cargo={st.cargo_holds} food={st.supplies_food} water={st.supplies_water}"
    )


def _at_title(ram) -> bool:
    return detect_screen(read_state(ram)) == Screen.TITLE_MENU


def run_beats(
    env,
    obs,
    info,
    beats: Iterable[CampaignBeat],
    *,
    on_beat: Callable[[BeatResult], None] | None = None,
    on_frame: Callable[[object], None] | None = None,
    start_frame: int = 0,
) -> list[BeatResult]:
    """Run ``beats`` back to back in one live session; stop at the first failure.

    A story chapter only ever rises within a game, so a drop means the game
    reset itself (game over -> attract demo). That fails the beat whatever the
    task concluded from the demo's town or sea screen.
    """
    frame = start_frame
    results: list[BeatResult] = []
    for beat in beats:
        if beat.skip_if is not None and beat.skip_if(env.get_ram()):
            continue
        began = frame
        chapter = story_point(env.get_ram())[0]
        beat.task.reset(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
        title_frames = 0
        while True:
            res = beat.task.step(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
            if res.status != TaskStatus.RUNNING:
                break
            obs, _reward, terminated, truncated, info = env.step(res.action.action if res.action is not None else IDLE)
            frame += 1
            if on_frame is not None:
                on_frame(obs)
            if terminated or truncated:
                res = None
                break
            if frame % 16 == 0:
                title_frames += _at_title(env.get_ram())  # the attract demo comes and goes
            if title_frames >= 3 and not isinstance(beat.task, BootNewGameTask):
                break
        ram = env.get_ram()
        point = story_point(ram)
        ok = res is not None and res.status == TaskStatus.SUCCESS
        reason = "" if ok else (res.reason or "failed" if res is not None else "env terminated")
        if res is not None and res.status == TaskStatus.RUNNING:
            reason = "game over: back at the title screen"
        elif point[0] < chapter:
            ok, reason = False, f"story fell from chapter {chapter} to {point[0]}: game over"
        elif ok and beat.story is not None and point < beat.story:
            ok, reason = False, f"story is at {point}, expected {beat.story}"
        if not ok:
            reason += f" | {describe_screen(read_state(ram))} | {read_dialog_text(ram)!r}"
        results.append(BeatResult(beat, ok, frame - began, frame, reason, summarize(ram)))
        if on_beat is not None:
            on_beat(results[-1])
        if not ok:
            break
    return results
