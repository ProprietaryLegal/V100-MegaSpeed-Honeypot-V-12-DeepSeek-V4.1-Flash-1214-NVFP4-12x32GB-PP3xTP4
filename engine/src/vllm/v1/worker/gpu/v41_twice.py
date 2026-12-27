# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TWICE in three stages: the order of a round that is run twice, and the way between boards Y and P.

    leg 0  X  layers 0-13                               -> Y   as every round
    leg 1  Y  layers 14-27, keeps the anchor            -> P   as every round
    leg 2  P  layers 28-35, keeps the state behind them -> Y   ``Way.back``
    leg 3  Y  mixer, corrected layers 24-27             -> P   ``Way.again``
    leg 4  P  corrected layers 28-35, exit rule, 36-39         samples as every round

Legs 2 to 4 repeat for a third pass. All of it lies inside one step of the engine. A board does its legs of a step before anything
of the next step, and every hand-over is taken on the card's stream: the host launches a leg without knowing what the leg before
made. So each wait is for work of a lower (step, leg), and the lowest one that waits can always go on. Board X takes no part.

A long read in pieces keeps to the same rule when a piece counts by the step in which its board launches it: a chunk begins on a board
in a later step than it ended on the board before (Lanes, rules 1 and 3). Boards X and Y launch their wait for a round's result behind
leg 3 (sample_tokens), so the rule also holds for the launches of a whole card, whose streams may share one hardware queue.

``TwiceRounds`` stands around the worker's hand-off (ReadLane) and exists only with an add-on loaded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from vllm import envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41.think_twice import How, read
from vllm.models.deepseek_v41.twice_stages import CORE, ROWS, BoardLayers, Last, Middle
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.v41_hop import HopSend, HopTake, HopTensors

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.contract import StagePlan
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_TWICE"
CUTS: Final = ((0, 14), (14, 28), (28, 40))
LONGEST: Final = 524_288  # tokens a chat; the longer-chats option was never measured together with this one
LOOK_BACK: Final = 127  # rows before its own that a row reads in a window


# --- what a step is


@dataclass(frozen=True)
class Idle:
    """No rows, or a warm-up step, which belongs to no chat."""


@dataclass(frozen=True)
class Reading:
    slot: int


@dataclass(frozen=True)
class Plain:
    slot: int
    request: str
    first: int  # position of its first row
    short: bool  # it was marked, but has fewer rows than a round that can be run twice


@dataclass(frozen=True)
class Twice:
    slot: int
    request: str
    first: int


Step = Idle | Reading | Plain | Twice


def step_of(schedule: SchedulerOutput) -> Step:
    """Every board reads the same schedule, so every board comes to the same answer."""
    counts, slots, marked = schedule.num_scheduled_tokens, schedule.v41_slots, schedule.v41_twice
    if not counts or slots is None:
        return Idle()
    if marked is None or len(counts) != 1:
        raise RuntimeError(f"{KNOB}: a step of {len(counts)} chats, {'without' if marked is None else 'with'} the scheduler's marks")
    ((request, rows),) = counts.items()
    slot, cached = slots[request], schedule.scheduled_cached_reqs
    # A request that comes, or comes back after it was stopped, comes as a new one.
    if request not in cached.req_ids or cached.is_context_phase(request) or rows > ROWS:
        return Reading(slot)
    first = cached.num_computed_tokens[cached.req_ids.index(request)]
    if request in marked and rows == ROWS:
        return Twice(slot, request, first)
    return Plain(slot, request, first, request in marked)


# --- the later passes' windows


@dataclass(frozen=True)
class Held:
    """The windows of the later passes hold this request's rows before ``upto``, as far as the text was kept."""

    request: str
    upto: int


class LaterWindows:
    """Which rows of a slot the later passes' windows lack. Boards Y and P each keep this table and never talk about it.

    A prompt empties a slot's entry. So the first round that thinks starts from copies of the first pass's rows, whether the chat
    is new, goes on, came out of the store or was stopped: its answers do not depend on what the slot held before."""

    def __init__(self) -> None:
        self.held: dict[int, Held] = {}

    def lacks(self, step: Step) -> range:
        """The rows to copy from the first windows before this step; they hold every row that was kept."""
        match step:
            case Idle():
                return range(0)
            case Reading(slot):
                self.held.pop(slot, None)
                return range(0)
            case Plain(slot, request, first):
                held = self.held.pop(slot, None)
                if held is not None and held.request == request:
                    # Behind ``first`` lie guesses of the round before that were not kept.
                    self.held[slot] = Held(request, min(held.upto, first))
                return range(0)
            case Twice(slot, request, first):
                held = self.held.get(slot)
                upto = held.upto if held is not None and held.request == request else 0
                self.held[slot] = Held(request, first + ROWS)
                return range(max(min(upto, first), first - LOOK_BACK, 0), first)


# --- the way between Y and P


class Way:
    """The two hand-overs a round has only when it is run twice. Both boards make them in the same order."""

    def __init__(self, back: HopSend | HopTake, again: HopSend | HopTake) -> None:
        self.back, self.again = back, again

    @classmethod
    def open(cls, pp: Any, tp: Any) -> Way:
        rank, me = tp.rank_in_group, pp.rank_in_group
        partner = pp.ranks[3 - me]
        # The taker's stream waits for the first tile: the way back takes some milliseconds, and a kernel that waited so long
        # would read host memory from half the card.
        take = lambda: HopTake(rank, pp.cpu_group, tp.cpu_group, partner, False, False, True)  # noqa: E731
        send = lambda: HopSend(rank, pp.cpu_group, partner)  # noqa: E731
        if me == 1:
            back = take()
            return cls(back, send())
        back = send()
        return cls(back, take())


# --- the boards


class Graphs(Protocol):
    """The recorded pieces of one board, one set a slot (``Middle``, ``Last``)."""

    def first(self, slot: int) -> Any:
        """Pass 0 with what it keeps. On Y: what goes to P, as every round gives it."""

    def again(self, slot: int, number: int) -> None: ...

    def finish(self, slot: int) -> Any:
        """On P: the model's output and the drafter's inputs, as every round gives them."""


class First:
    """Board X: a round run twice is a round."""

    def __call__(self, step: Step, run: Callable[[], Any]) -> Any:
        return run()


class MiddleBoard:
    """Board Y. ``run`` is the whole step as it was, up to and including the hand-off to P."""

    def __init__(self, runner: Any, pieces: Middle, graphs: Graphs, way: Way) -> None:
        self.runner, self.pieces, self.graphs, self.way = runner, pieces, graphs, way
        self.windows = LaterWindows()

    def __call__(self, step: Step, run: Callable[[], Any]) -> Any:
        lacks = self.windows.lacks(step)
        if not isinstance(step, Twice):
            return run()
        slot, pieces = step.slot, self.pieces
        with replaced(self.runner, lambda: self.graphs.first(slot)):
            result = run()
        if lacks:
            pieces.corrected.catch_up(slot, lacks.start, len(lacks))
        for number in range(1, pieces.addon.how.passes):
            left = self.way.back()
            pieces.left.keep(left.hidden, left.pre)
            self.graphs.again(slot, number)
            self.way.again(HopTensors(pieces.out.hidden, pieces.out.pre))
        return result


class LastBoard:
    """Board P. Its later legs lie inside the runner's forward, before anything is sampled."""

    def __init__(self, runner: Any, pieces: Last, graphs: Graphs, way: Way) -> None:
        self.runner, self.pieces, self.graphs, self.way = runner, pieces, graphs, way
        self.windows = LaterWindows()

    def __call__(self, step: Step, run: Callable[[], Any]) -> Any:
        lacks = self.windows.lacks(step)
        if not isinstance(step, Twice):
            return run()
        with replaced(self.runner, lambda: self._forward(step.slot, lacks)):
            return run()

    def _forward(self, slot: int, lacks: range) -> Any:
        pieces, state = self.pieces, self.pieces.states[0]
        self.graphs.first(slot)
        if lacks:
            pieces.corrected.catch_up(slot, lacks.start, len(lacks))
        for number in range(1, pieces.addon.how.passes):
            self.way.back(HopTensors(state.hidden, state.pre))
            came = self.way.again()
            pieces.came.keep(came.hidden, came.pre)
            self.graphs.again(slot, number)
            state = pieces.states[number]
        return self.graphs.finish(slot)


@contextmanager
def replaced(runner: Any, forward: Callable[[], Any]) -> Iterator[None]:
    """For one step the runner calls ``forward`` where it replays a round's graph (GPUModelRunner.v41_twice)."""
    calls = 0

    def once() -> Any:
        nonlocal calls
        calls += 1
        return forward()

    if runner.v41_twice is not None:
        raise RuntimeError(f"{KNOB}: a round begins inside another one")
    runner.v41_twice = once
    try:
        yield
    finally:
        runner.v41_twice = None
    if calls != 1:
        raise RuntimeError(f"{KNOB}: the runner replayed {calls} graphs for a round run twice; the other board waits for one")


class TwiceRounds:
    """The worker's hand-off, with rounds that are run twice."""

    def __init__(self, handoff: Any, board: First | MiddleBoard | LastBoard) -> None:
        self.handoff, self.board = handoff, board
        self.rounds = self.short = 0

    def execute(self, schedule: SchedulerOutput, run_model: Callable, may_overlap_next: Callable) -> Any:
        step = step_of(schedule)
        if isinstance(step, Twice):
            self.rounds += 1
            if self.rounds == 1:
                logger.info("%s: the first round run twice (slot %d)", KNOB, step.slot)
        elif isinstance(step, Plain) and step.short:
            self.short += 1
            logger.info("%s: a thinking round of fewer than %d rows ran once (%d so far)", KNOB, ROWS, self.short)
        return self.board(step, lambda: self.handoff.execute(schedule, run_model, may_overlap_next))

    def forward_launched(self, output: Any) -> None:
        self.handoff.forward_launched(output)

    def close(self) -> None:
        self.handoff.close()


def check_layout(stage: StagePlan, core_layers: range, *, hop6: bool, slices: bool, groups: bool, context: int) -> None:
    """Said at the start, never found out in a round."""
    if stage.stages != 3 or (stage.first, stage.stop) != CUTS[stage.rank]:
        raise ValueError(f"{KNOB}: {stage.stages} stages, this one {stage.first}-{stage.stop - 1}; needs three, cut at 14 and 28")
    if core_layers != CORE:
        raise ValueError(f"{KNOB}: the add-on repeats layers {core_layers.start}-{core_layers.stop - 1}, this server is cut for 24-35")
    if not hop6 or not slices:
        raise ValueError(f"{KNOB} needs VLLM_V41_PP_HOP6=1 and VLLM_V41_READ_SLICES (rounds of six rows, one step at a time)")
    if groups:
        raise ValueError(f"{KNOB} excludes VLLM_V41_MULTI_ROWS=1: a round run twice is one chat's")
    if context > LONGEST:
        raise ValueError(
            f"{KNOB}: this server is set for chats of {context:,} tokens; think twice is for chats of up to {LONGEST:,}. Whether both "
            "fit on the cards was not measured: switch one of the two options off"
        )


def open_rounds(
    handoff: Any, runner: GPUModelRunner, pp: Any, tp: Any, folder: str, *, hop6: bool, slices: bool, groups: bool, context: int,
) -> TwiceRounds:
    """Called by every worker behind its other hand-overs, only with an add-on named. A folder that is not a whole and right add-on
    stops the start here (AddOnError), on every board."""
    model = runner.get_model().model
    stage: StagePlan = model.stage
    addon = read(folder, How.parse(envs.VLLM_V41_TWICE_HOW), tp.rank_in_group)
    check_layout(stage, addon.core, hop6=hop6, slices=slices, groups=groups, context=context)
    if stage.rank == 0:
        return TwiceRounds(handoff, First())
    if runner.v41_multi_seq is None or not runner.compilation_config.cudagraph_mode.has_full_cudagraphs():
        raise ValueError(f"{KNOB} needs VLLM_V41_MULTI_SEQ=1 and full CUDA graphs: a round run twice has no other form")
    from vllm.v1.worker.gpu.v41_twice_graphs import RecordedPieces

    buffers, device, hidden = runner.input_buffers, runner.device, model.config.hidden_size
    layers = BoardLayers(model, addon, buffers.positions)
    pieces: Middle | Last
    if stage.rank == 1:
        pieces = Middle(layers.addon, layers, hidden, device)
    else:
        pieces = Last(layers.addon, layers, hidden, device, buffers.input_ids)
    graphs = runner.v41_multi_seq.recorder = RecordedPieces(runner, pieces)
    way = Way.open(pp, tp)
    if isinstance(pieces, Middle):
        return TwiceRounds(handoff, MiddleBoard(runner, pieces, graphs, way))
    return TwiceRounds(handoff, LastBoard(runner, pieces, graphs, way))
