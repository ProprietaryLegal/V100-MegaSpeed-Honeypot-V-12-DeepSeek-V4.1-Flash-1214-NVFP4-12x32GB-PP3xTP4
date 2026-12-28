# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TAIL6=1: all that lies between the choice of a round's tokens and the drafter's layers, in DRAFT5's first launch (kernels/v41draft5/round.cu).

The engine makes some twenty-five launches there. This one writes

  the books   the request's state after the round, the drafter's five places and their slots: the values of input_batch.py's post_update and of
              spec_decode/dflash/speculator.py's prepare step;
  the keys    that the round leaves in the drafter's three caches;
  the start   the last token's row, as draft5.py writes it without this switch.

The model makes a key in two projections: it takes the residual behind three of the target's layers, multiplies by main_proj, normalises (main_norm), multiplies
by the draft layer's wkv and normalises again (kv_norm). What main_norm divides a row by is one number, and kv_norm divides it out again, so one matrix a layer
does both: M = wkv diag(main_norm) main_proj, merged once at the load, in FP16. A key is then as near to the definition as the two projections bring it, 2.6 %,
nearly all of it the FP8 round trip behind them (public 1214 weights). Each card multiplies its quarter of the outputs, and the cards exchange them inside the
launch.

Only guesses hang on the keys, and the target checks every guess. A prompt's rows, a group of requests and a round whose tokens another path chose keep the
launches they had.
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41draft5_bind as d5
from vllm.models.deepseek_v41.draft5 import Draft5, Window
from vllm.models.deepseek_v41.draft_chain import HIDDEN, ROWS
from vllm.models.deepseek_v41.draft_pack import lane_columns

logger = init_logger(__name__)

KNOB = "VLLM_V41_TAIL6"
OWN = d5.KEY // d5.CARDS  # of a key's numbers, those a card computes
Fp8 = tuple[Tensor, Tensor]  # E4M3 numbers, and the power of two of each 32 x 32 of them


@dataclass(frozen=True)
class Prepared:
    """What the load leaves for the rounds: a card's quarter of the three layers' M, and every card's box."""

    matrix: Tensor  # [LAYERS, TAPS, OWN / 32, HIDDEN / 8, 32, 8] FP16: of 32 outputs each lane of mma.m8n8k4 has one
    boxes: tuple[int, ...]


def _values(matrix: Fp8) -> Tensor:
    numbers, scale = matrix
    power = torch.exp2(scale.view(torch.uint8).float() - 127)
    return numbers.view(torch.float8_e4m3fn).float() * power.repeat_interleave(32, 0).repeat_interleave(32, 1)


def merge(main_proj: Fp8, main_norm: Tensor, wkv: Sequence[Fp8], rank: int) -> Tensor:
    """``Prepared``'s matrix."""
    if len(wkv) != d5.LAYERS or main_proj[0].shape != (HIDDEN, d5.TAPS * HIDDEN) or any(w[0].shape != (d5.KEY, HIDDEN) for w in wkv):
        raise ValueError(f"{KNOB}: main_proj {tuple(main_proj[0].shape)}, wkv {[tuple(w[0].shape) for w in wkv]}")
    on = main_norm.device
    lanes = lane_columns(on)
    matrix = torch.empty(d5.LAYERS, d5.TAPS, OWN // 32, HIDDEN // 8, 32, 8, dtype=torch.float16, device=on)
    left = [(_values(w) * main_norm.float())[rank * OWN : (rank + 1) * OWN] for w in wkv]
    for tap in range(d5.TAPS):
        first = tap * HIDDEN
        right = _values((main_proj[0][:, first : first + HIDDEN], main_proj[1][:, first // 32 : (first + HIDDEN) // 32]))
        for layer, w in enumerate(left):
            product = w @ right
            rounded = product.half()
            off = float((rounded.float() - product).norm() / product.norm())
            if not off <= 2.0**-11:  # what rounding can do to numbers inside FP16's range
                raise ValueError(f"{KNOB}: layer {layer}, tap {tap}: the merged matrix does not fit into FP16, {off:.1e} off")
            matrix[layer, tap] = rounded.view(OWN // 32, 32, HIDDEN // 8, 8)[:, lanes].transpose(1, 2)
    return matrix


@dataclass(frozen=True)
class Requests:
    """What the runner keeps of every request, its slot first."""

    last: Tensor  # [slots, 1] int64, the last token written
    total: Tensor  # [slots] int32, tokens so far
    all: Tensor  # [slots, tokens] int32
    bins: Tensor  # [slots, vocabulary] int32, how often each token was written
    computed: Tensor  # [slots] int32, positions that stand

    def __post_init__(self) -> None:
        for name, t in vars(self).items():
            if t.dtype != (torch.int64 if name == "last" else torch.int32) or len(t) != len(self.total) or not t.is_contiguous():
                raise ValueError(f"{KNOB}: `{name}` is not what the runner keeps of its requests: {tuple(t.shape)} {t.dtype}")

    def of(self, slot: int) -> dict[str, int]:
        """Where one request's begin."""
        if not 0 <= slot < len(self.total):
            raise ValueError(f"{KNOB}: request {slot} of {len(self.total)}")
        return {name: t.data_ptr() + slot * t.stride(0) * t.element_size() for name, t in vars(self).items()}


@dataclass(frozen=True)
class Chosen:
    """A round of one request, right behind the choice of its tokens: ``kept`` [1] of ``tokens`` [1, width] were written after ``positions`` [rows]."""

    slot: int
    taps: Sequence[Tensor]  # [rows, 5120] FP16 each: the residual behind three of the target's layers
    positions: Tensor
    tokens: Tensor
    kept: Tensor


class Tail6:
    """The launch on one card of four, with all that keeps its address from round to round."""

    def __init__(self, launches: Draft5, prepared: Prepared, requests: Requests, windows: Sequence[Window], predicted: Tensor, most: int) -> None:
        """``windows``, ``predicted`` [5]: the drafter's, as its graph reads them; here places, slots and predicted places are written. A request has at most
        ``most`` positions."""
        caches, at = [layer.window.kv_cache for layer in launches.layers], windows[0]
        if len({(w.positions.data_ptr(), w.slots.data_ptr(), w.table.data_ptr(), w.block) for w in windows}) != 1:
            raise ValueError(f"{KNOB} needs the three draft layers in one cache group")
        if any(c.dtype != torch.float16 or c.shape[1:] != (at.block, d5.KEY) or c.stride() != (caches[0].stride(0), d5.KEY, 1) for c in caches):
            raise ValueError(f"{KNOB}: draft caches of {[(tuple(c.shape), c.stride(), c.dtype) for c in caches]} in pages of {at.block}")
        if any(t.dtype != torch.int64 or t.shape != (ROWS,) or not t.is_contiguous() for t in (at.positions, at.slots, predicted)) or at.table.dtype != torch.int32:
            raise ValueError(f"{KNOB}: the drafter's places {[(tuple(t.shape), t.dtype) for t in (at.positions, at.slots, predicted, at.table)]}")
        self.launches, self.prepared, self.requests, self.window, self.predicted, self.most = launches, prepared, requests, at, predicted, most
        self.sums = torch.zeros(d5.LAYERS, d5.TAPS, d5.CHECKED, OWN, dtype=torch.float32, device=launches.device)
        self.arrived = torch.zeros(d5.LAYERS, dtype=torch.int32, device=launches.device)
        three = lambda tensors: (ct.c_void_p * d5.LAYERS)(*(t.data_ptr() for t in tensors))  # noqa: E731
        self.keys = d5.Keys(
            box=(ct.c_void_p * d5.CARDS)(*prepared.boxes), matrix=prepared.matrix.data_ptr(), norm=three(layer.kv_norm for layer in launches.layers),
            rope=launches.rope.data_ptr(), cache=three(caches), sums=self.sums.data_ptr(), arrived=self.arrived.data_ptr(), stride=caches[0].stride(0),
            length=len(launches.rope) - 1, rank=launches.rank,
        )  # fmt: skip

    def __call__(self, step: Chosen, rejected: Tensor, key: int, temperature: float, bank: int) -> None:
        """``rejected`` [1] takes the count of the round's other rows. The last three: the figures of the draws behind it."""
        rows = step.positions.numel()
        ints = all(t.dtype == kind and t.is_contiguous() for t, kind in ((step.positions, torch.int64), (step.tokens, torch.int64), (step.kept, torch.int32), (rejected, torch.int32)))
        taps = len(step.taps) == d5.TAPS and all(t.shape == (rows, HIDDEN) and t.dtype == torch.float16 and t.is_contiguous() and not t.data_ptr() % 16 for t in step.taps)
        if not ints or not taps or not 1 <= rows <= d5.CHECKED or step.tokens.numel() < rows or step.kept.numel() != 1 or rejected.numel() != 1:
            raise ValueError(f"{KNOB}: a round of {rows} rows, taps {[(tuple(t.shape), t.dtype) for t in step.taps]}, tokens {tuple(step.tokens.shape)}, kept {tuple(step.kept.shape)}")
        self.keys.tap = (ct.c_void_p * d5.TAPS)(*(t.data_ptr() for t in step.taps))
        start = self.launches.start_of(0, step.tokens.data_ptr(), step.kept.data_ptr(), key, temperature, bank)
        books = d5.Books(
            positions=step.positions.data_ptr(), table=self.window.table.data_ptr(), rejected=rejected.data_ptr(), at=self.window.positions.data_ptr(),
            predicted=self.predicted.data_ptr(), map=self.window.slots.data_ptr(), pages=self.window.table.numel(), block=self.window.block, most=self.most, rows=rows,
            **self.requests.of(step.slot),
        )  # fmt: skip
        self.launches.launch("round", d5.Round(start, self.keys, books), 1)


def build(library: ct.CDLL, main_proj: nn.Module, main_norm: Tensor, projections: Sequence[nn.Module]) -> Prepared:
    """Collective, once per last-stage worker, at the load. ``projections``: the three draft layers' wkv."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    fp8 = lambda linear: (linear.weight.data, linear.weight_scale_inv.data)  # noqa: E731
    matrix = merge(fp8(main_proj), main_norm, [fp8(p) for p in projections], group.rank_in_group)
    torch.cuda.empty_cache()  # the merge's FP32 matrices
    boxes = tuple(int(b) for b in CustomAllreduce.create_shared_buffer(d5.KEY_BOX, group=group.cpu_group))
    if error := library.draft5_round_open(boxes[group.rank_in_group]):
        raise RuntimeError(f"{KNOB}: this card's box, CUDA error {error}")
    group.barrier()  # nobody may write into a box before its owner has opened it
    logger.info("%s=1 active: a round's books, the drafter's keys from %.1f MiB and its first row in one launch, rank %d", KNOB, matrix.nbytes / 2**20, group.rank_in_group)
    return Prepared(matrix, boxes)
