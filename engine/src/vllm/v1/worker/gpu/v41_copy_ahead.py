# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply the scheduler's explicit starts on each pipeline stage.

A plain step reads the answer ring. Behind and Again invalidate older
answers by generation and supply the last token, guesses and position.
Causal reads see only rows already rewritten after a rejected suffix.

X and Y save the Engram and ratio-2 candidates and metadata before each
early step. P keeps the scores used to draw the last three sets of guesses.
Draws use the request key and the row position. Only one chat at a time
can need the extra banks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vllm.logger import init_logger
from vllm.v1.core.sched.v41_copy_ahead import KNOB, ROWS, Behind, Explicit, Fault
from vllm.v1.worker.gpu.buffer_utils import async_copy_to_gpu

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.model import DeepseekV41Model
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)
KEPT = ROWS + 1  # a round can commit 0 to 6 rows: seven candidates


class Uncommitted:
    """
    What a round leaves for its commit on a board that holds such state: the
    candidates and the metadata of the Engram history (first board) and of its ratio-2
    compressors. Two banks, filled in turn.
    """

    def __init__(self, model: DeepseekV41Model) -> None:
        states = [model.hash_state] if model.stage.is_first else []
        states += model._ratio2_states()
        self.parts = [
            (
                state,
                state.candidates.new_zeros((2, KEPT, *state.candidates.shape[1:])),
                state.metadata.new_zeros((2, 3)),
            )
            for state in states
        ]
        self.held: list[tuple[str, int] | None] = [None, None]
        self.next = 0

    def put_by(self, chat: str, start: int) -> None:
        bank, self.next = self.next, 1 - self.next
        for state, candidates, metadata in self.parts:
            candidates[bank].copy_(state.candidates[:KEPT])
            metadata[bank].copy_(state.metadata)
        self.held[bank] = (chat, start)
        # A wrong bonus can repeat a void round at exactly its old start.
        # Only the newest candidates at that position can still be committed.
        if self.held[self.next] == (chat, start):
            self.held[self.next] = None

    def bring_back(self, chat: str, start: int) -> None:
        if (chat, start) not in self.held:
            raise Fault(
                f"{KNOB}: the rows of {chat} at {start} are not put by ({self.held})"
            )
        bank = self.held.index((chat, start))
        for state, candidates, metadata in self.parts:
            state.candidates[:KEPT].copy_(candidates[bank])
            state.metadata.copy_(metadata[bank])


class CopyAheadRunner:
    """
    Called by the runner in every step, when the step's slot is bound and before its
    inputs are prepared.
    """

    def __init__(self, runner: GPUModelRunner) -> None:
        self.runner = runner
        self.model: DeepseekV41Model = runner.get_model().model
        self.uncommitted = (
            Uncommitted(self.model) if self.model.stage_commit is not None else None
        )
        logger.info(
            "%s active (runner): rounds the scheduler gives the tokens of; %d "
            "states put by, two rounds of them",
            KNOB,
            0 if self.uncommitted is None else len(self.uncommitted.parts),
        )

    def begin(self, told: Explicit | None) -> None:
        speculator = self.runner.speculator
        if speculator is not None:
            speculator.copied_round = isinstance(told, Behind)
        if told is None:
            return
        index = self.runner.req_states.req_id_to_index[told.chat]
        self._inputs(index, told)
        if self.uncommitted is not None:
            self._stage(self.uncommitted, told)
        coupling = None if speculator is None else speculator.model.max_coupling
        if coupling is not None:
            if isinstance(told, Behind):
                coupling.keep_guesses(index, told.start)
            else:
                coupling.go_back(index, told.after)

    def _inputs(self, index: int, told: Explicit) -> None:
        handler, states = self.runner.pp_handler, self.runner.req_states
        assert handler is not None
        handler.req_idx_gen_np[index] += (
            1  # the answers in the ring are not for this round
        )
        tokens = async_copy_to_gpu(
            np.array(told.tokens, dtype=np.int64), device=self.runner.device
        )
        states.last_sampled_tokens[index].copy_(tokens[:1])
        states.draft_tokens[index].copy_(tokens[1:])
        states.num_computed_tokens.gpu[index].fill_(told.start)
        states.total_len.gpu[index].fill_(told.start + 1)

    def _stage(self, uncommitted: Uncommitted, told: Explicit) -> None:
        """
        The runner's hook before the forward then commits the rows between the armed
        forward and this one (StageCommit.before_forward).
        """
        commit = self.model.stage_commit
        if isinstance(told, Behind):
            if commit.forward != (told.chat, told.start - ROWS):
                raise Fault(
                    f"{KNOB}: a round at {told.start}, the last forward was "
                    f"{commit.forward}"
                )
            uncommitted.put_by(*commit.forward)
        elif commit.forward != (told.chat, told.after):
            uncommitted.bring_back(told.chat, told.after)
            commit.go_back(told.chat, told.after)
