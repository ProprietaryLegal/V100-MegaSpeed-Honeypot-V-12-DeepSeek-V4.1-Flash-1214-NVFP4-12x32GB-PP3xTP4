# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INPUTS_AHEAD: the first board prepares a chat's next decode round while the last board still drafts.

A chat that writes gives the first board the same step again and again: six rows of one request. What the graph of that step reads (token
ids, positions, lengths, block table, slot mapping) comes from the round's result on the card and from host numbers that are the same in
every round. The launches for it take the host longer than the last board's drafter runs, so all boards stood still between two rounds.

Between two rounds of a chat lie empty steps, so many that the round's result reaches the head of the ring of sampled tokens. The engine
sends them before the round is answered. Behind the empty step that brings the result there, the first board takes it out of the ring, as
the next step would do first, and launches the whole preparation behind it. The next step finds one of these:

- nothing prepared: it does everything itself, as without the switch;
- prepared, and it is the round expected: it takes the inputs and replays its graph. New blocks for the request came with it: their two
  launches are made again, behind the write of the blocks;
- prepared, but the chat ended, another chat or prompt runs, or COPY_AHEAD
  supplies explicit tokens. Only the ring advanced. Preparation writes those
  buffers again on the same stream.

So the card gets today's launches in today's order, and between them some that write only those buffers and wait for nothing. No board
waits for another in a new way, and a round takes the same bytes either way. ``check`` prepares every round a second time in the ordinary
way, compares all of it and uses the ordinary one.

Beside a prompt chunk (VLLM_V41_READ_SLICES) nothing is prepared. The step that brings or moves a chunk begins with an empty half; a chunk
that ends in the same step puts its result into the ring behind that half, so the ring must not be turned there. And the board has the
chunk's layers to run between two rounds.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.models.deepseek_v41.contract import worker_seats
from vllm.v1.core.sched.v41_read_slices import Empty
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.v41_round_ahead import RoundAhead, Running, start_round_ahead

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

SWITCH: Final = "VLLM_V41_INPUTS_AHEAD"
ROWS: Final = 6
SAY_EVERY: Final = 1024  # rounds


@dataclass(frozen=True)
class Round:
    """A chat's last step, a decode round: its next one is expected to be the same step."""

    request: str
    schedule: SchedulerOutput
    desc: BatchExecutionDescriptor


@dataclass(frozen=True)
class Inputs:
    """What a step reads, all of it launched. The host's counts in ``batch`` are those of the step that takes it."""

    batch: InputBatch
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor
    slot_mappings_by_layer: dict[str, torch.Tensor]
    attn_metadata: dict[str, Any]
    running: Running | None = None  # VLLM_V41_ROUND_AHEAD: the step's graph too

    def on_card(self) -> dict[str, torch.Tensor]:
        batch = self.batch
        return {
            "idx_mapping": batch.idx_mapping,
            "expanded_idx_mapping": batch.expanded_idx_mapping,
            "expanded_local_pos": batch.expanded_local_pos,
            "query_start_loc": batch.query_start_loc,
            "seq_lens": batch.seq_lens,
            "input_ids": batch.input_ids,
            "positions": batch.positions,
            "logits_indices": batch.logits_indices,
            "cu_num_logits": batch.cu_num_logits,
            **{f"block_table_{i}": table for i, table in enumerate(self.block_tables)},
            "slot_mappings": self.slot_mappings,
        }

    def on_host(self) -> dict[str, Any]:
        """Every other field of the batch: names, counts and lengths the host uses."""
        card = self.on_card()
        return {field.name: getattr(self.batch, field.name) for field in fields(self.batch) if field.name not in card}


@dataclass(frozen=True)
class Ahead:
    """The ring is turned for the next step, and the inputs of ``round`` are launched once more for it."""

    round: Round
    inputs: Inputs


def is_round(schedule: SchedulerOutput) -> str | None:
    """The one request of a step of six decode rows, else None."""
    if schedule.total_num_scheduled_tokens != ROWS or len(schedule.num_scheduled_tokens) != 1:
        return None
    request = next(iter(schedule.num_scheduled_tokens))
    drafts = schedule.scheduled_spec_decode_tokens.get(request)
    if drafts is None or len(drafts) != ROWS - 1 or schedule.has_structured_output_requests:
        return None
    return request


class InputsAhead:
    """Owns the rounds expected again and what was launched for the next step."""

    def __init__(self, runner: GPUModelRunner, check: bool, sliced: bool, graphs: RoundAhead | None = None) -> None:
        self.runner, self.check, self.graphs = runner, check, graphs
        self.sliced = sliced  # VLLM_V41_READ_SLICES: the engine says of every step what it is
        self.rounds: dict[int, Round] = {}  # by the request's index; no step but rounds and empty ones since
        self.ahead: Ahead | None = None
        self.launched = self.taken = self.moved = self.unused = 0
        logger.info("%s=%s active: the next round's inputs are launched behind the round's result", SWITCH, "check" if check else "1")

    def note(self, schedule: SchedulerOutput, desc: BatchExecutionDescriptor) -> None:
        """A step with tokens runs. Only a round replayed as a graph is prepared again."""
        request = is_round(schedule) if desc.cg_mode == CUDAGraphMode.FULL else None
        if request is None:
            self.rounds.clear()
        else:
            self.rounds[self.runner.req_states.req_id_to_index[request]] = Round(request, schedule, desc)

    def launch(self, schedule: SchedulerOutput) -> None:
        """A step without tokens is done."""
        if isinstance(schedule.v41_read, Empty) != self.sliced:
            self.rounds.clear()  # the empty half of a chunk's step, which is not over
            return
        self._launch()

    def launch_behind_tokens(self) -> None:
        """VLLM_V41_ROUND_AHEAD: a step with tokens is done, its own result is awaited. Of several chats that write, the next one's round comes
        without an empty step between. Behind any step but a round nothing is expected."""
        if self.graphs is not None:
            self._launch()

    def _launch(self) -> None:
        """Prepares a round if its chat's result is the next in the ring."""
        if self.ahead is not None:
            raise RuntimeError(f"{SWITCH}: prepared twice without a step in between")
        runner = self.runner
        handler = runner.pp_handler
        assert handler is not None
        result = handler.queue[0]
        if result is None or result.idx_mapping_np.shape != (1,):
            return
        index = int(result.idx_mapping_np[0])
        expected = self.rounds.get(index)
        if (
            expected is None
            or runner.req_states.req_id_to_index.get(expected.request) != index
            or handler.req_idx_gen_np[index] != result.gen_at_receive_np[0]
            or not result.need_sampled_mask[0]
        ):
            return
        graph = None if self.graphs is None else self.graphs.graph(expected.desc, index)
        runner.turn_ring()
        self.launched += 1
        inputs = self._prepare(expected.schedule, expected.desc)
        if self.graphs is not None and graph is not None:
            assert expected.schedule.v41_slots is not None
            inputs = replace(inputs, running=self.graphs.launch(graph, expected.schedule.v41_slots[expected.request]))
        self.ahead = Ahead(expected, inputs)

    def _prepare(self, schedule: SchedulerOutput, desc: BatchExecutionDescriptor) -> Inputs:
        batch = self.runner.prepare_inputs(schedule, desc)
        return self._attention(batch, desc)

    def _attention(self, batch: InputBatch, desc: BatchExecutionDescriptor) -> Inputs:
        runner = self.runner
        block_tables, slot_mappings = runner.prepare_attn(batch)
        return Inputs(
            batch,
            block_tables,
            slot_mappings,
            build_slot_mappings_by_layer(slot_mappings, runner.kv_cache_config),
            runner.model_state.prepare_attn(
                batch, desc.cg_mode, block_tables, slot_mappings, runner.attn_groups, runner.kv_cache_config
            ),
        )

    def turned(self, schedule: SchedulerOutput) -> Ahead | None:
        """At a step's start: what was launched for it. The ring is turned then already. A round that runs for another step than this one is
        taken back before anything of this one."""
        ahead, self.ahead = self.ahead, None
        if ahead is not None and ahead.inputs.running is not None and not self._expected(ahead, schedule):
            ahead.inputs.running.take_back()
            return replace(ahead, inputs=replace(ahead.inputs, running=None))
        return ahead

    @staticmethod
    def _expected(ahead: Ahead, schedule: SchedulerOutput) -> bool:
        return (
            is_round(schedule) == ahead.round.request
            and not schedule.scheduled_new_reqs
            and schedule.v41_round is None
        )

    def take(self, ahead: Ahead, schedule: SchedulerOutput, desc: BatchExecutionDescriptor) -> Inputs | None:
        """The step's inputs if it is the round that was prepared. Called after the step's new blocks are written."""
        if not self._expected(ahead, schedule) or desc != ahead.round.desc:
            if ahead.inputs.running is not None:
                raise RuntimeError(f"{SWITCH}: a round runs as {ahead.round.desc}, its step came as {desc}")
            self.unused += 1
            return None
        inputs = replace(ahead.inputs, batch=self._counted(ahead.inputs.batch))
        moved = any(blocks is not None for blocks in schedule.scheduled_cached_reqs.new_block_ids)
        if moved:
            inputs = self._attention(inputs.batch, desc)
            self.moved += 1
        self.taken += 1
        if self.taken == 1 or self.taken % SAY_EVERY == 0:
            logger.info(
                "%s: %d rounds found their inputs launched, %d of them with new blocks; %d times another step came, %d of those with tokens",
                SWITCH, self.taken, self.moved, self.launched - self.taken, self.unused,
            )
        return replace(self._checked(inputs, schedule, desc) if self.check else inputs, running=ahead.inputs.running)

    def _counted(self, batch: InputBatch) -> InputBatch:
        """The host's own numbers, as ``GPUModelRunner.prepare_inputs`` reads them, of this step."""
        states, index = self.runner.req_states, batch.idx_mapping_np
        computed = states.num_computed_tokens_np[index]
        prefill = states.num_computed_prefill_tokens[index]
        lengths = np.zeros(batch.num_reqs_after_padding, dtype=np.int32)
        np.add(computed, batch.num_scheduled_tokens, out=lengths[: batch.num_reqs])
        prefilling = prefill < batch.prefill_len_np
        if prefilling.any():
            raise RuntimeError(f"{SWITCH}: a request in its prompt was taken for a decode round")
        return replace(
            batch,
            num_computed_tokens_np=computed,
            num_computed_prefill_tokens_np=prefill,
            seq_lens_cpu_upper_bound=torch.from_numpy(lengths),
        )

    def _checked(self, given: Inputs, schedule: SchedulerOutput, desc: BatchExecutionDescriptor) -> Inputs:
        """``check``: everything prepared the ordinary way, compared with what was launched ahead."""
        card = {name: value.clone() for name, value in given.on_card().items()}  # both ways write the same buffers
        ordinary = self._prepare(schedule, desc)
        wrong = [name for name, value in ordinary.on_card().items() if not torch.equal(value, card[name])]
        host = given.on_host()
        wrong += [name for name, value in ordinary.on_host().items() if not np.array_equal(value, host[name])]
        if wrong:
            raise RuntimeError(f"{SWITCH}=check: round {self.taken} was given other inputs: {', '.join(wrong)}")
        return ordinary


def start_inputs_ahead(runner: GPUModelRunner) -> InputsAhead | None:
    """For the first of several stages. The others get None: their hosts are ahead of their cards already."""
    graphs = start_round_ahead(runner)
    value = envs.VLLM_V41_INPUTS_AHEAD
    if value == "0":
        return None
    parallel = runner.parallel_config
    if (
        runner.v41_multi_seq is None
        or not runner.use_pp
        or runner.use_dcp
        or runner.lora_config is not None
        or runner.lookup_drafts is not None
        or runner.use_async_scheduling
        # Two stages on a card: taking the round's result is itself a launch that waits there, beside the other stage's work.
        or any(seat.shared for seat in worker_seats(parallel.pipeline_parallel_size, parallel.tensor_parallel_size))
    ):
        raise ValueError(
            f"{SWITCH} is for DeepSeek-V4.1's slots in two or more stages with cards of their own, without lookup drafts, LoRA, DCP or async "
            "scheduling"
        )
    if not runner.is_first_pp_rank:
        return None
    return InputsAhead(runner, value == "check", envs.VLLM_V41_READ_SLICES != "0", graphs)
