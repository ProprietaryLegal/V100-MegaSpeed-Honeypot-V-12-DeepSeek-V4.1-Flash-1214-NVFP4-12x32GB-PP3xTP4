# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROUND_AHEAD: the first board also runs a chat's next decode round before a step asks for it.

VLLM_V41_INPUTS_AHEAD launches what the next round reads behind the drafts. The round itself still waited for the host: the engine had to
hear of the last round and send the next one, and each of the board's four workers had to launch its graph; the four wait for each other in
the graph's first sum. Here the graph lies behind its inputs on every card. The host's part of the round, its books and the hand-off to
the next board, follows while the board computes.

The step that comes next is one of these:

- that round, nearly always: it takes the rows the graph gives and goes on with its books;
- another one (the chat ended, a prompt came in between): first the round is taken back. A commit of no token leaves the state the round
  found: the kernels keep it for a count of 0. Its KV rows and window rows stay behind the chat's end, as those of rejected drafts do.

With several chats the next step may be another one's round with no empty step between: then it is prepared behind the step with tokens.

A round is launched only if whatever the last one kept, 1 to 6 tokens, leads to the same graph, and its rows lie in blocks and pages the
chat has; else the step launches it itself. All of this follows from the steps alone, so the four cards of the board decide alike.

A round that was taken back has overwritten up to six window rows more than the scheduler has seen: RingTrack counts them after every
round, there and in every worker (ring_rows_ahead).

``check`` takes every such round back and runs it once more in its own step, and compares the rows it hands on and the chat's own state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.core.sched.v41_multi_seq import ROUND_ROWS, SNAPSHOT_HIT_KNOB, snapshot_hit_requested

if TYPE_CHECKING:
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

SWITCH: Final = "VLLM_V41_ROUND_AHEAD"
SAY_EVERY: Final = 1024  # rounds


@dataclass(frozen=True)
class Running:
    """A round on the card that no step has asked for yet. Its rows lie in the slot's own place, where only the slot's rounds write."""

    owner: RoundAhead
    slot: int
    graph: BatchExecutionDescriptor
    rows: IntermediateTensors

    def take_back(self) -> None:
        self.owner.take_back(self)

    def asked_for(self, graph: BatchExecutionDescriptor) -> IntermediateTensors:
        """Its step has come; ``graph`` is what that would run. Returns the round's rows."""
        return self.owner.asked_for(self, graph)


class RoundAhead:
    """Launches the next round's graph, hands its rows to the step that asks, or takes it back."""

    def __init__(self, runner: GPUModelRunner, check: bool) -> None:
        self.runner, self.check = runner, check
        self.asked = self.taken_back = self.open = 0
        logger.info("%s=%s active: the next round's graph is launched behind its inputs", SWITCH, "check" if check else "1")

    def graph(self, desc: BatchExecutionDescriptor, index: int) -> BatchExecutionDescriptor | None:
        """Before the ring turns: the graph of the next round of the chat with this index, and pages for its rows. None: it is not certain yet."""
        runner = self.runner
        assert runner.v41_multi_seq is not None and runner.cudagraph_manager is not None
        runner.v41_multi_seq.bind_pending()  # its pages and its graphs
        start = int(runner.req_states.num_computed_tokens_np[index])  # of the round whose result comes now
        least, most = start + 1 + ROUND_ROWS, start + 2 * ROUND_ROWS
        graph, longest = (runner.cudagraph_manager.select_attention_graph(desc, torch.tensor([end], dtype=torch.int32)) for end in (least, most))
        if graph != longest or most > min(self._places(index), runner.max_model_len):
            self.open += 1
            return None
        runner.v41_multi_seq.state.make_room(most)
        return graph

    def _places(self, index: int) -> int:
        """How many tokens the chat's blocks hold."""
        tables = self.runner.block_tables
        return int((tables.num_blocks.np[:, index] * np.array(tables.kernel_block_sizes)).min())

    def launch(self, graph: BatchExecutionDescriptor, slot: int) -> Running:
        """Behind the round's inputs."""
        runner = self.runner
        assert runner.cudagraph_manager is not None
        if runner._live_rows is not None:
            runner._live_rows.expect(True)
        return Running(self, slot, graph, runner.cudagraph_manager.run_fullgraph(graph))

    def take_back(self, running: Running) -> None:
        self.taken_back += 1
        self._undo(running)

    def _undo(self, running: Running) -> None:
        assert self.runner.v41_multi_seq is not None
        self.runner.v41_multi_seq.bind(running.slot)
        self.runner.get_model().model.take_back()

    def asked_for(self, running: Running, graph: BatchExecutionDescriptor) -> IntermediateTensors:
        if graph != running.graph:
            raise RuntimeError(f"{SWITCH}: a round runs as {running.graph}, its step asks for {graph}")
        self.asked += 1
        if self.asked == 1 or self.asked % SAY_EVERY == 0:
            logger.info(
                "%s: %d rounds ran before their step, %d were taken back; %d were left to their step",
                SWITCH, self.asked, self.taken_back, self.open,
            )
        return self._checked(running) if self.check else running.rows

    def _checked(self, running: Running) -> IntermediateTensors:
        """``check``: the step runs the round again itself, over the state the first run found."""
        assert self.runner.cudagraph_manager is not None
        first = {name: value.clone() for name, value in self._left(running.rows, running.slot).items()}
        self._undo(running)
        rows = self.runner.cudagraph_manager.run_fullgraph(running.graph)
        wrong = [
            name
            for name, value in self._left(rows, running.slot).items()
            if not torch.equal(value.view(torch.uint8), first[name].view(torch.uint8))
        ]
        if wrong:
            raise RuntimeError(f"{SWITCH}=check: round {self.asked} was not the same before its step: {', '.join(wrong)}")
        return rows

    def _left(self, rows: IntermediateTensors, slot: int) -> dict[str, torch.Tensor]:
        """What a round leaves: the rows for the next board and the chat's own state, not yet committed."""
        slots = self.runner.get_model().model.v41_slots
        rings = {f"window ring {i}": ring for i, ring in enumerate(slots.rings(slot))}
        return {**rows.tensors, **slots.diag_values(slot), **rings}


def start_round_ahead(runner: GPUModelRunner) -> RoundAhead | None:
    """For the first of several stages. Every worker and the scheduler must have the same switch: their RingTracks count alike."""
    value = envs.VLLM_V41_ROUND_AHEAD
    if value == "0":
        return None
    slots = runner.v41_multi_seq
    if envs.VLLM_V41_INPUTS_AHEAD == "0" or slots is None or slots.group_size != 1 or not snapshot_hit_requested():
        raise ValueError(f"{SWITCH} needs VLLM_V41_INPUTS_AHEAD=1, {SNAPSHOT_HIT_KNOB}=1 and one request per forward")
    if not runner.is_first_pp_rank:
        return None
    return RoundAhead(runner, check=value == "check")
