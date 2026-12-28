# SPDX-License-Identifier: Apache-2.0
"""Run VLLM_V41_READ_SLICES on one pipeline stage.

The scheduler sends each chunk to all boards at once. Each worker keeps it
until Lanes gives it a turn. Rounds, empty steps and small prompts still go
through LeanHandoff.

A Seat owns the buffers a chunk reads again after a pause, including its
Engram reader and rotation rows. Shelf puts the shared Python attributes
back when the chunk resumes. The generator keeps its local variables and
the request slot owns the rings, keys and history.

Process completions and sampled tokens when the step arrives. A drop that
depends on a pending save waits until the step after that chunk is sampled.

With READ_HALF the first board has three seats for the same chat. The last
board helps with their attention before it runs its own chunk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch

from vllm import envs, forward_context
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import multi_rows, read_half, run_ahead
from vllm.models.deepseek_v41.parts import Parts
from vllm.models.deepseek_v41.step_rope import StepRope
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.v41_read_slices import (
    LAYOUTS,
    SMALL,
    Braid,
    Empty,
    Lane,
    Lanes,
    Part,
    Uncut,
    Work,
)
from vllm.v1.core.sched.v41_store import DropOp, MarkSaveOp, SaveOp
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    LateOutput,
    ModelRunnerOutput,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.v41_chunk_handoff import ChunkHandoff
from vllm.v1.worker.gpu.v41_pp_handoff import LeanHandoff

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner

logger = init_logger(__name__)
KNOB = "VLLM_V41_READ_SLICES"
Result = ModelRunnerOutput | IntermediateTensors | None
Place = tuple[object, str]  # an object and the name of one of its attributes


class PartDone(LateOutput):
    """The answer of a step that samples nothing: the card has run this board's part."""

    def __init__(self) -> None:
        self.event = torch.cuda.Event(blocking=True)  # the thread that waits sleeps
        self.event.record()

    def get_output(self) -> ModelRunnerOutput:
        self.event.synchronize()
        return EMPTY_MODEL_RUNNER_OUTPUT


class Shelf:
    """The values of some attributes while their owner, a chunk, waits. ``swap``
    exchanges them with what stands there."""

    def __init__(self, places: list[Place]) -> None:
        self.places = places
        self.values = [getattr(owner, name) for owner, name in places]

    def swap(self) -> None:
        here = [getattr(owner, name) for owner, name in self.places]
        for (owner, name), value in zip(self.places, self.values, strict=True):
            setattr(owner, name, value)
        self.values = here


@dataclass(frozen=True)
class Free:
    pass


@dataclass
class Under:
    """A chunk between its first piece here and its last."""

    number: int
    schedule: SchedulerOutput
    slot: int
    parts: Parts[Result]
    own: Shelf  # the chunk's own buffers, given back at its end
    shared: Shelf  # what every forward sets for itself
    done: int = 0
    pieces: int | None = None  # the forward says it before its first piece
    sent: bool = False


class Seat:
    """A place for one chunk on one worker: its buffers, and the chunk that runs or
    waits. The seats of a lane share its
    hand-offs."""

    def __init__(self, runner: GPUModelRunner, handoff: ChunkHandoff) -> None:
        before = torch.cuda.memory_allocated()
        self.runner, self.inner, self.handoff = (
            runner,
            runner.get_model().model,
            handoff,
        )
        self.engram_io = self.inner.chunk_engram_io()
        self.step_rope = (
            None
            if self.inner.step_rope is None
            else StepRope(self.inner.window_rope.device)
        )
        self.buffers: list[tuple[object, str, object]] | None = None
        self.now: Free | Under = Free()
        self.running = (
            False  # inside ``run``: a forward that is launched now is the chunk's
        )
        self.bytes = torch.cuda.memory_allocated() - before

    def own_buffers(self) -> list[tuple[object, str, object]]:
        """Made at the first chunk (a warm-up step): the runner's own are there only
        after its KV cache."""
        if self.buffers is None:
            runner, tables, before = (
                self.runner,
                self.runner.block_tables,
                torch.cuda.memory_allocated(),
            )
            mine = [torch.zeros_like(t) for t in tables.input_block_tables]
            self.buffers = [
                (
                    runner,
                    "input_buffers",
                    InputBuffers(
                        runner.max_num_reqs,
                        runner.max_num_tokens,
                        runner.device,
                        runner.input_buffers.dummy_positions,
                    ),
                ),
                (tables, "input_block_tables", mine),
                (tables, "input_block_table_ptrs", tables._make_ptr_tensor(mine)),
                (tables, "slot_mappings", torch.zeros_like(tables.slot_mappings)),
            ]
            if runner.intermediate_tensors is not None:
                behind = {
                    k: v[SMALL:] for k, v in runner.intermediate_tensors.tensors.items()
                }
                self.buffers.append(
                    (runner, "intermediate_tensors", IntermediateTensors(behind))
                )
            if self.engram_io is not None:
                self.buffers.append((self.inner, "engram_io", self.engram_io))
            if self.step_rope is not None:
                self.buffers.append((self.inner, "step_rope", self.step_rope))
            self.bytes += torch.cuda.memory_allocated() - before
            logger.info(
                "%s: a waiting chunk's own buffers take %.1f MiB of this card",
                KNOB,
                self.bytes / 2**20,
            )
        return self.buffers

    def _shared_places(self) -> list[Place]:
        runner, inner, slots = self.runner, self.inner, self.runner.v41_multi_seq
        assert slots is not None
        places: list[Place] = [
            (forward_context, "_forward_context"),
            (run_ahead, "_step"),
            (multi_rows, "_STEP"),
            (inner, "_v41_skip_layer"),
            (inner, "_v41_has_metadata"),
            (inner, "v41_plan"),
            *(
                (inner._v41_shared, name)
                for name in ("metadata", "valid", "topk", "export", "angles")
            ),
            (slots, "selected"),
            (slots, "plan"),
            (slots.state, "group_plan"),
            (runner, "execute_model_state"),
            (runner.mixed_prefill_timer, "active"),
        ]
        store = slots.state.v41_store_worker
        if store is not None:
            places += [
                (store, name) for name in ("pending", "restores", "awaiting", "warmup")
            ]
        if read_half.ON:
            places.append((inner._v41_shared, "far"))
        return places

    def begin(
        self,
        number: int,
        schedule: SchedulerOutput,
        forward: Callable[[IntermediateTensors | None], Parts[Result]],
    ) -> None:
        """``forward``: the chunk's own, from what the board before hands over."""
        if not isinstance(self.now, Free):
            raise RuntimeError(
                f"{KNOB}: chunk {number} begins while chunk {self.now.number} waits"
            )
        assert schedule.v41_slots is not None
        (slot,) = schedule.v41_slots.values()
        handed = None if self.handoff.bulk_take is None else self.handoff.take(schedule)
        shared = Shelf(self._shared_places())
        buffers = self.own_buffers()
        own = Shelf([(owner, name) for owner, name, _ in buffers])
        for owner, name, value in buffers:
            setattr(owner, name, value)
        self.now = Under(number, schedule, slot, forward(handed), own, shared)

    def go_on(self) -> None:
        """Takes the chunk up again behind a stop."""
        now = self.now
        assert isinstance(now, Under) and self.runner.v41_multi_seq is not None
        now.own.swap()
        now.shared.swap()
        self.runner.v41_multi_seq.bind(now.slot)

    def run(self, part: int, of: int) -> bool:
        """Runs the chunk up to the end of its part ``part`` of ``of``. True when it has
        ended here."""
        self.running = True
        ended = self._run(part, of)
        self.running = False
        return ended

    def launched(self, output: IntermediateTensors) -> None:
        """All of the chunk's layers here are on the card: it leaves now, before any
        bookkeeping."""
        now = self.now
        assert isinstance(now, Under)
        if self.handoff.bulk_send is not None:
            leave = (
                self.handoff.send
                if self.handoff.open is None
                else self.handoff.departed
            )
            leave(now.schedule, output)
        now.sent = True

    def run_uncut(self) -> None:
        """A chunk that nobody else waits for, from its first layer here to its last.
        VLLM_V41_PP_EARLY: it may leave in parts."""
        now = self.now
        assert isinstance(now, Under)
        if self.handoff.bulk_send is not None:
            self.inner.depart = self.handoff.departure(now.schedule)
        self.run(1, 1)
        self.inner.depart = None

    def _run(self, part: int, of: int) -> bool:
        now = self.now
        assert isinstance(now, Under)
        while part == of or now.pieces is None or now.done < part * now.pieces // of:
            try:
                now.done, now.pieces = next(now.parts)
            except StopIteration:
                if part != of:
                    raise RuntimeError(
                        f"{KNOB}: chunk {now.number} ended in part {part} "
                        f"of {of} on this board"
                    ) from None
                if not now.sent:
                    raise RuntimeError(
                        f"{KNOB}: chunk {now.number} ended and was not handed on"
                    ) from None
                # its buffers are free; the rest stands as behind every step
                now.own.swap()
                self.now = Free()
                return True
        now.own.swap()
        now.shared.swap()
        return False


def split_schedule(output: SchedulerOutput) -> tuple[SchedulerOutput, SchedulerOutput]:
    """A step that brings a chunk: what it does for every request now, and the chunk's
    own part, which waits."""
    ops = output.v41_store_ops
    now = replace(
        SchedulerOutput.make_empty(),
        finished_req_ids=output.finished_req_ids,
        free_encoder_mm_hashes=output.free_encoder_mm_hashes,
        preempted_req_ids=output.preempted_req_ids,
        v41_slots={},
        v41_store_ops=None
        if ops is None
        else tuple(op for op in ops if isinstance(op, DropOp)),
    )
    chunk = replace(
        output,
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=None,
        v41_store_ops=None
        if ops is None
        else tuple(op for op in ops if not isinstance(op, DropOp)),
    )
    return now, chunk


def pieces_to_come(schedules: Iterable[SchedulerOutput]) -> set[str]:
    """The store's pieces that these chunks' saves make."""
    saves = [
        op for s in schedules for op in s.v41_store_ops or () if isinstance(op, SaveOp)
    ]
    return {piece.id for op in saves for piece in (*op.new, op.head)}


class ReadLane:
    """``half``: this board's side of VLLM_V41_READ_HALF, on the first and the last."""

    def __init__(
        self,
        rounds: LeanHandoff,
        runner: GPUModelRunner,
        max_rows: int,
        half: read_half.First | read_half.Last | None = None,
    ) -> None:
        self.rounds, self.runner, self.half = rounds, runner, half
        self.board, boards = rounds.pp.rank_in_group, rounds.pp.world_size
        self.answers = rounds.tp.rank_in_group == 0
        self.last = self.board == boards - 1
        self.ms = int(envs.VLLM_V41_READ_SLICES)
        layout = LAYOUTS[boards]
        self.lanes = Lanes(boards, layout.lag[self.ms], read_half.ON)
        before = torch.cuda.memory_allocated()
        handoff = ChunkHandoff(
            rounds, Lane.READ.value, max_rows, layout.own_copy[self.board]
        )
        way = torch.cuda.memory_allocated() - before
        self.seat = Seat(runner, handoff)
        self.seat.bytes += way
        self.seats = [self.seat]
        if isinstance(half, read_half.First):
            self.seats += [Seat(runner, handoff) for _ in range(read_half.THIRDS - 1)]
        self.schedules: dict[int, SchedulerOutput] = {}
        # Chunks that have ended here and are sampled in a later step.
        self.ended: dict[int, ExecuteModelState] = {}
        self.drops: list[DropOp] = []  # those that wait for a save
        logger.info(
            "%s=%d active (stage %d, TP rank %d)",
            KNOB,
            self.ms,
            self.board,
            rounds.tp.rank_in_group,
        )

    def execute(
        self,
        schedule: SchedulerOutput,
        run_model: Callable[
            [SchedulerOutput, IntermediateTensors | None],
            Result | AsyncModelRunnerOutput,
        ],
        may_overlap_next: Callable[[int, bool], bool],
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        schedule = self._with_drops_due(schedule)
        step, rows = schedule.v41_read, schedule.total_num_scheduled_tokens
        if isinstance(step, Part):
            if (step.enter is not None) != (rows > 0):
                raise RuntimeError(f"{KNOB}: {step} with {rows} rows")
        elif (
            isinstance(step, Empty)
            and rows
            or not isinstance(step, Empty | Uncut | None)
        ):
            raise RuntimeError(f"{KNOB}: {step} with {rows} rows")
        elif rows <= SMALL:
            self.seat.handoff.poll()
            return self.rounds.execute(schedule, run_model, may_overlap_next)

        now, chunk = split_schedule(schedule)
        self.rounds.execute(now, run_model, may_overlap_next)
        if isinstance(step, Part):
            return self._advance(step, chunk)
        # Uncut (None: a warm-up step): through every board in this one step.
        if not self.lanes.empty():
            raise RuntimeError(
                f"{KNOB}: a prompt step of {rows} rows came uncut beside a "
                "waiting chunk"
            )
        if self.seat.handoff.bulk_take is not None:
            self.seat.handoff.expect(chunk)
        self._begin(-1, chunk)
        self.seat.run_uncut()
        self._end(-1)
        self.runner.execute_model_state = self.ended.pop(-1)
        return None

    def _with_drops_due(self, schedule: SchedulerOutput) -> SchedulerOutput:
        """The step with the drops that may run in it: neither its own that must wait,
        nor without the ones that waited."""
        if not self.drops and not self.schedules:
            return schedule
        ops = schedule.v41_store_ops or ()
        drops = self.drops + [op for op in ops if isinstance(op, DropOp)]
        if not drops:
            return schedule
        to_come = pieces_to_come(self.schedules.values())
        self.drops = [op for op in drops if to_come & set(op.chunks)]
        due = tuple(op for op in drops if not to_come & set(op.chunks))
        return replace(
            schedule,
            v41_store_ops=due + tuple(op for op in ops if not isinstance(op, DropOp)),
        )

    def _advance(self, step: Part, chunk: SchedulerOutput) -> LateOutput | None:
        if step.enter is not None:
            if step.enter.lane is not Lane.READ:
                raise RuntimeError(
                    f"{KNOB}: the workers have no passing lane: {step.enter}"
                )
            self.schedules[step.enter.number] = chunk
        works, out = self.lanes.advance(step.enter, step.parts)
        if (None if out is None else out.number) != step.out:
            raise RuntimeError(
                f"{KNOB}: the engine expects chunk {step.out} to end, this worker {out}"
            )
        first, mine = works[0], works[self.board]
        if self.last and isinstance(first, Braid):
            if not isinstance(self.half, read_half.Last):
                raise RuntimeError(
                    f"{read_half.KNOB}: the last board has nothing to help with"
                )
            self.half.help(first.step)
        before = works[self.board - 1] if self.board else None
        leaves = None if before is None else before.leaves(self.board - 1)
        handoff = self.seat.handoff
        if isinstance(mine, Work) and mine.first == 0:
            # Its landing place becomes free, before the next chunk is expected (rule 8:
            # it may come in this same step).
            self._begin(mine.cut.number, self.schedules[mine.cut.number])
        if leaves is not None:
            handoff.expect(self.schedules[leaves.number])
        else:
            handoff.poll()
        if isinstance(mine, Braid):
            self._braid(mine)
        elif mine is not None:
            self._work(mine)
        if out is None:
            return PartDone() if self.answers and step.answer == self.board else None
        del self.schedules[out.number]
        if self.runner.execute_model_state is not None:
            raise RuntimeError(
                f"{KNOB}: a step waits to be sampled while chunk {out.number} ends"
            )
        self.runner.execute_model_state = self.ended.pop(out.number)
        return None

    def _begin(self, number: int, chunk: SchedulerOutput) -> None:
        for seat in self.seats:
            # all of them at the first chunk, a warm-up step: a server that serves takes
            # no more
            seat.own_buffers()
        self.seat.begin(
            number,
            chunk,
            lambda handed: self.runner.execute_parts(
                chunk, handed, halves=self.ms == 15
            ),
        )

    def _braid(self, braid: Braid) -> None:
        """VLLM_V41_READ_HALF, the first board's step: a third of each of its chunks, in
        turns of a piece."""
        half, step = self.half, braid.step
        if not isinstance(half, read_half.First):
            raise RuntimeError(f"{read_half.KNOB}: the first board has nobody to ask")
        with half.step(step):
            if self.answers:
                logger.info_once("%s ran: X asks P for layers 1-13", read_half.KNOB)
            for place, piece in read_half.turns(step.thirds):
                number, start = braid.works[place].cut.number, step.starts[place]
                seat, chunk = (
                    self.seats[number % len(self.seats)],
                    self.schedules[number],
                )
                if piece:
                    seat.go_on()
                else:
                    run = partial(self._half_parts, half, chunk, start, step.opens)
                    seat.begin(number, chunk, run)
                if seat.run(piece + 1, read_half.PIECES):
                    self._end(number)

    def _half_parts(
        self,
        half: read_half.First,
        chunk: SchedulerOutput,
        start: int,
        opens: bool,
        handed: IntermediateTensors | None,
    ) -> Parts[Result]:
        parts = self.runner.execute_parts(chunk, handed, halves=False, overlapped=True)
        for op in chunk.v41_store_ops or ():
            if isinstance(op, MarkSaveOp):
                from vllm.v1.worker.gpu.v41_read_half import protect_mark

                slots = self.runner.v41_multi_seq
                assert slots is not None
                worker = slots.state.v41_store_worker
                if worker is None:
                    raise read_half.Fault(
                        f"{read_half.KNOB}: mark at {op.prompt_end} without store"
                    )
                (chat,) = chunk.num_scheduled_tokens
                parts = protect_mark(worker, chat, op, parts)
        return half.parts(start, opens, parts)

    def _work(self, work: Work) -> None:
        if work.first:
            self.seat.go_on()
        if self.seat.run(work.end, work.cut.parts[self.board]):
            self._end(work.cut.number)

    def _end(self, number: int) -> None:
        """The chunk has run all its layers here and, but for the last board, is on its
        way to the next."""
        runner = self.runner
        state, runner.execute_model_state = runner.execute_model_state, None
        assert state is not None
        batch = state.input_batch
        if self.last:
            # The drafter's graphs read the block table where the rounds have it.
            runner.block_tables.gather_block_tables(
                batch.idx_mapping, num_reqs_padded=batch.num_reqs_after_padding
            )
        elif not state.advanced:
            # The chat's next chunk may begin here before this one is sampled.
            runner.postprocess_num_computed_tokens(batch)
            state = state._replace(advanced=True)
        self.ended[number] = state

    def forward_launched(self, output: IntermediateTensors) -> None:
        """The runner, right behind an eager forward."""
        for seat in self.seats:
            if seat.running:
                return seat.launched(output)
        self.rounds.forward_launched(output)

    def close(self) -> None:
        self.rounds.close()
        self.seat.handoff.close()
        if self.half is not None:
            self.half.close()
