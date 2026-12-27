# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TWICE in three stages: the recorded pieces of a round that is run twice, on boards Y and P.

A round's own graph stays as it is. Each slot gets, in its graph's work space, one graph more for every piece of work between two
hand-overs (twice_stages.py), recorded in the order in which a round replays them:

    Y  first (layers 14-27, keeps the anchor)    again (mixer, 24-27)
    P  first (layers 28-35)                      again (28-35)            finish (exit rule, 36-39, norm)

A later piece reads what the first one left of the step (its mask of rows, its angles). That lies in the work space, which other
slots' rounds write over (VLLM_V41_SLOT_GRAPHS_SHARE), and is right because a board launches the pieces of a round one behind the
other, nothing between them. What anybody else reads, the output of ``finish``, is copied out of the work space, as every round's is.

Recording computes nothing. So each piece is played once as soon as it is recorded: the next one is warmed up on real numbers, and a
graph that cannot run ends the start, not the first chat.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context
from vllm.models.deepseek_v41.twice_stages import ROWS, Last, Middle
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CapturedAttentionState,
    CudaGraphManager,
    ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.v41_multi_seq import single_seq_scheduler_config, slot_compilation_config

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

M = TypeVar("M", bound=CudaGraphManager)


@dataclass(frozen=True)
class SlotGraphs:
    first: ModelCudaGraphManager
    again: tuple[CudaGraphManager, ...]  # of pass 1, 2
    finish: CudaGraphManager | None  # board P
    output: tuple[torch.Tensor, list[torch.Tensor]] | None  # board P: where ``finish`` leaves the model's output and the drafter's inputs


def shape(manager: CudaGraphManager) -> BatchExecutionDescriptor:
    """The one graph this manager records."""
    descs = [d for some in manager._capture_descs.values() for d in some]
    if len(descs) != 1 or descs[0].cg_mode != CUDAGraphMode.FULL or (descs[0].num_tokens, descs[0].num_reqs) != (ROWS, 1):
        raise RuntimeError(f"VLLM_V41_TWICE: a round of {ROWS} rows of one chat needs one full graph, the settings give {descs}")
    return descs[0]


class RecordedPieces:
    """``Graphs`` of v41_twice.py. ``V41MultiSeqRunner.capture_remaining`` calls ``record`` for every slot."""

    def __init__(self, runner: GPUModelRunner, pieces: Middle | Last) -> None:
        self.runner, self.pieces = runner, pieces
        self.slots: list[SlotGraphs] = []

    def _manager(self, kind: type[M], plain: ModelCudaGraphManager) -> M:
        config = copy(self.runner.vllm_config)
        config.scheduler_config = single_seq_scheduler_config(config)
        config.compilation_config = slot_compilation_config(config.compilation_config, (ROWS,))
        manager = kind(config, self.runner.device, plain.cudagraph_mode, decode_query_len=1)
        manager.pool, manager.capture_context = plain.pool, plain.get_capture_context()
        shape(manager)
        return manager

    def _play(self, manager: CudaGraphManager) -> None:
        torch.accelerator.synchronize()  # the warm-up ran on the recording's stream, a replay runs on the runner's
        manager.run_fullgraph(shape(manager))
        torch.accelerator.synchronize()

    def record(self, slot: int, plain: ModelCudaGraphManager) -> None:
        """With the slot bound and its own graphs recorded. Every card of a board does the same in the same order."""
        if slot != len(self.slots):
            raise RuntimeError(f"VLLM_V41_TWICE: slot {slot} recorded behind {len(self.slots)} slots")
        runner, pieces = self.runner, self.pieces
        model, last = runner.get_model().model, isinstance(pieces, Last)
        context: ForwardContext | None = None

        def pass_0(**inputs: Any) -> Any:
            nonlocal context
            context = get_forward_context()
            model.twice_at = pieces.at
            try:
                out = runner.model(**inputs)
            finally:
                model.twice_at = None
            # P's pass 0 ends before layer 36 and gives the runner nothing: ``finish`` does.
            return out[:, 0, :1] if last else out

        first = self._manager(ModelCudaGraphManager, plain)
        first.capture(
            pass_0, runner.model_state, runner.input_buffers, runner.intermediate_tensors, runner.block_tables, runner.attn_groups,
            runner.kv_cache_config, has_lora=False, use_aux_hidden_state_outputs=False, progress_bar_desc=f"Think twice, slot {slot}",
        )
        self._play(first)

        def piece(work: Callable[[], None]) -> CudaGraphManager:
            def forward(_mode: CUDAGraphMode) -> None:
                with override_forward_context(context):
                    work()

            manager = self._manager(CudaGraphManager, plain)
            manager.capture(lambda _desc: (forward, CapturedAttentionState(None, {})), f"Think twice, slot {slot}")
            self._play(manager)
            return manager

        again = tuple(piece(lambda n=number: pieces.again(n)) for number in range(1, pieces.addon.how.passes))
        if not isinstance(pieces, Last):
            self.slots.append(SlotGraphs(first, again, None, None))
            return
        output: tuple[torch.Tensor, list[torch.Tensor]] | None = None

        def finish() -> None:
            nonlocal output
            out, taps = pieces.finish()
            if output is None:  # in the warm-up, so outside the work space
                output = torch.empty_like(out), [torch.empty_like(tap) for tap in taps]
            for to, new in zip((output[0], *output[1]), (out, *taps), strict=True):
                to.copy_(new)

        last_piece = piece(finish)
        self.slots.append(SlotGraphs(first, again, last_piece, output))

    def first(self, slot: int) -> Any:
        manager = self.slots[slot].first
        return manager.run_fullgraph(shape(manager))

    def again(self, slot: int, number: int) -> None:
        manager = self.slots[slot].again[number - 1]
        manager.run_fullgraph(shape(manager))

    def finish(self, slot: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        graphs = self.slots[slot]
        assert graphs.finish is not None and graphs.output is not None
        graphs.finish.run_fullgraph(shape(graphs.finish))
        return graphs.output
