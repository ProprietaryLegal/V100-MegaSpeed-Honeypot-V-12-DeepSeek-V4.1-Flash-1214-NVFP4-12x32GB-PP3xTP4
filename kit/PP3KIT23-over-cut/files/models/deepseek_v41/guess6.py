# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_GUESS6=1: with VLLM_V41_DRAFT5, a round's five guesses without reading the output head whole (kernels/v41draft5/guess.cu).

The head has 124 MB a card, and every round of the drafter read it whole for five rows, then the Markov table once a guess. Here a coarse head of 768 directions
at four bits a weight (12 MB a card) ranks the words. Only the leaders, three of every 512 words for each guess, get their base score from the head's own rows.

What a guess is drawn from is written down whole, in the check's own ``score``: the score of every word, exact for the leaders and rough for the rest. The check
(max_coupling.py) keeps a guess by that law, so a written text keeps the target's law whatever the coarse head says. For a greedy request the target's own choice
decides, as before.

``FILE`` holds the directions and the table for the whole vocabulary. It is made from the model's weights and is not part of this repository, so the switch
stays off here. The directions were found from the head's own rows and the drafter's states on public texts: they carry the scores' spread over both. Judged on
texts they had not seen, 2,265 places that decide: the greedy guess is the text's word in 77.13 % against 77.26, the chance of the text's word is 0.7459 against 0.7464.
``mark`` tells the head they were made from: each word's row times one fixed line of numbers. The load makes the same product with the head that it has.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41draft5_bind as d5
from vllm.models.deepseek_v41.draft5 import Draft5, address
from vllm.models.deepseek_v41.draft_chain import HIDDEN, ROWS
from vllm.models.deepseek_v41.draft_tokens import DraftTokens
from vllm.models.deepseek_v41.live_rows import DEAD
from vllm.models.deepseek_v41.max_coupling import MaxCoupling

logger = init_logger(__name__)

KNOB = "VLLM_V41_GUESS6"
FILE = Path(__file__).with_suffix(".pt")
STEPS, PIECES = d5.DIRECTIONS // 32, HIDDEN // 32  # of 32 inputs, in the coarse table and in the head
Head = Callable[[Tensor], Tensor]


def blocks_for(words: int) -> int:
    return -(-words // d5.WORDS)


def dealt(codes: Tensor) -> Tensor:
    """The coarse table [words, 24, 4] as the blocks read it: [blocks, 16 warps, 24, 32 lanes, 4]. Word v is place v // blocks of block v % blocks."""
    blocks, word = blocks_for(len(codes)), torch.arange(len(codes), device=codes.device)
    table = torch.zeros((blocks * d5.WORDS, STEPS, 4), dtype=torch.int32, device=codes.device)
    table[word % blocks * d5.WORDS + word // blocks] = codes
    return table.view(blocks, d5.WORDS // d5.LANES, d5.LANES, STEPS, 4).transpose(2, 3).contiguous()


def line(device: torch.device) -> Tensor:
    """What ``mark`` is the head's product with: [1, 5120]."""
    return torch.sin(torch.arange(HIDDEN, dtype=torch.float64) * 1.7 + 0.3).float().to(device)[None]


class Guess6:
    """The two launches on one card of four, behind the drafter's layers."""

    def __init__(self, launches: Draft5, picks: DraftTokens, coupling: MaxCoupling, head: Head, planes: Sequence[Tensor], norm: Tensor, held: dict[str, Tensor], boxes: Sequence[int]) -> None:
        """``head``: FP16 rows [n, 5120] to this card's scores. ``planes``: its low bits, fifth bits and scales. ``norm``: the drafter's last. ``held``: the file's
        tensors, whole. ``boxes``: every card's."""
        words, vocab, device, i32, f32 = len(picks.weight), len(picks.embed), launches.device, torch.int32, torch.float32
        shapes = {
            "down": ((HIDDEN, d5.DIRECTIONS), torch.int8), "unit": ((d5.DIRECTIONS,), f32), "column": ((HIDDEN,), f32),
            "size": ((vocab,), f32), "codes": ((vocab, STEPS, 4), i32), "mark": ((vocab,), f32),
        }  # fmt: skip
        if {name: (tuple(t.shape), t.dtype) for name, t in held.items()} != shapes:
            raise ValueError(f"{KNOB}: the file does not hold a coarse head for {vocab} words")
        if words % 32 or vocab != d5.CARDS * words or picks.trust is None or len(set(boxes)) != d5.CARDS or any(not b or b % 16 for b in boxes):
            raise ValueError(f"{KNOB}: a card with {words} of {vocab} words, live rows {picks.trust is not None}, boxes {len(set(boxes))}")
        for plane, wide in zip(planes, (PIECES * 16, PIECES * 4, PIECES * 4), strict=True):
            if plane.numel() * plane.element_size() != words * wide or plane.data_ptr() % 16 or not plane.is_contiguous():
                raise ValueError(f"{KNOB}: the head is not {words} words of five bits: {[tuple(p.shape) for p in planes]}")
        mine = slice(picks.start, picks.start + words)
        mark, product = held["mark"][mine].to(device), head(line(device).half())[0, :words].float()
        if not (apart := float((product - mark).abs().amax() / mark.abs().amax())) < 2e-3:
            raise ValueError(f"{KNOB}: the file was made from another head ({apart:.2g} apart)")
        self.launches, self.picks, self.coupling, self.planes, self.boxes, self.words = launches, picks, coupling, tuple(planes), tuple(boxes), words
        self.norm, self.down, self.unit = norm.detach().float().contiguous(), held["down"].to(device).T.contiguous(), held["unit"].to(device)
        half_sum = 0.5 * (self.down.float() * self.unit[:, None]).sum(0)
        self.shift_of = torch.stack((self.norm * held["column"].to(device), self.norm * half_sum), 1).contiguous()
        self.table, self.size = dealt(held["codes"][mine].to(device)), held["size"][mine].to(device, copy=True)
        new = lambda dtype, *shape: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
        self.x, self.y, self.shift = new(torch.float16, ROWS, HIDDEN), new(torch.float16, ROWS, d5.DIRECTIONS), new(f32, ROWS, 2)
        self.turn = new(i32, 1)

    def __call__(self, hidden: Tensor, predicted: Tensor, out: Tensor) -> None:
        """The drafter's five rows before its last norm to the guesses ``out`` [5], the same on every card. ``predicted`` [5]: their positions."""
        first, p, c, f16, f32, i64 = self.launches.first, self.picks, self.coupling, torch.float16, torch.float32, torch.int64
        assert p.trust is not None
        head, high, step = (t.data_ptr() for t in self.planes)
        self.launches.launch("look", d5.Look(
            hidden=address("hidden", hidden, f32, ROWS, HIDDEN), norm=address("the last norm", self.norm, f32, HIDDEN), down=self.down.data_ptr(), unit=self.unit.data_ptr(),
            shift_of=self.shift_of.data_ptr(), trust_of=address("trust", p.trust_hidden, f32, HIDDEN), x=self.x.data_ptr(), y=self.y.data_ptr(), shift=self.shift.data_ptr(),
            trust=p.trust.data_ptr(),
        ))  # fmt: skip
        self.launches.launch("guess", d5.Guess(
            box=(ct.c_void_p * d5.CARDS)(*self.boxes), rank=self.launches.rank, start=p.start, count=self.words, vocab=len(p.embed), dead=DEAD, pitch=c.pitch, scale=c.scale,
            y=self.y.data_ptr(), shift=self.shift.data_ptr(), x=self.x.data_ptr(), table=self.table.data_ptr(), size=self.size.data_ptr(), head=head, high=high, step=step,
            code=address("the Markov rows", p.code, torch.int32, self.words, d5.RANK // 32, 4), row=address("their scales", p.row, f32, self.words, 4),
            embed=address("the Markov embedding", p.embed, f16, len(p.embed), d5.RANK), token=address("its scales", p.table, f32, len(p.embed), 4),
            anchor=first.anchor.data_ptr(), key=first.key.data_ptr(), temperature=first.temperature.data_ptr(), bank=self.launches.bank.data_ptr(),
            positions=address("the guesses' positions", predicted, i64, ROWS), tokens=address("the guesses", out, i64, ROWS),
            trust=p.trust.data_ptr(), trust_embed=address("trust", p.trust_embed, f32, d5.RANK), row_cost=p.row_cost.data_ptr(), turn=self.turn.data_ptr(),
            score=address("the scores", c.score, f32, len(c.score), ROWS, c.pitch), drawn=address("the guesses drawn", c.drawn, i64, len(c.drawn), ROWS, 2),
        ))  # fmt: skip


def read(path: Path) -> dict[str, Tensor]:
    """The file, whose digest stands beside it."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{KNOB}: digest mismatch at {path}")
    return torch.load(path, weights_only=True, mmap=True)


def build(launches: Draft5, picks: DraftTokens, coupling: MaxCoupling, lm_head: nn.Module, norm: Tensor) -> Guess6:
    """Collective, once per last-stage worker, after DRAFT5, the picks and the check."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.model_executor.layers.quantization import gguf_dmv13_dense as dense

    projection = getattr(lm_head, "_v41_dmv13_projection", None)
    if projection is None or projection.formats != [dense.Q5K]:
        raise ValueError(f"{KNOB} needs the head in planes of five bits (dense_tm.attach_lm_head)")
    group = get_tp_group()
    boxes = [int(b) for b in CustomAllreduce.create_shared_buffer(d5.GUESS_BOX, group=group.cpu_group)]
    if error := launches.library.draft5_guess_open(boxes[group.rank_in_group]):
        raise RuntimeError(f"{KNOB}: this card's box, CUDA error {error}")
    group.barrier()  # nobody may write into a box before its owner has emptied it
    planes = (projection.codes[0], projection.high[0], projection.scale[0])
    guess = Guess6(launches, picks, coupling, lambda x: lm_head.quant_method.apply(lm_head, x, bias=None), planes, norm, read(FILE), boxes)
    held = sum(t.numel() * t.element_size() for t in (guess.table, guess.down, guess.size, guess.shift_of))
    logger.info("%s=1 active: norm, head and five guesses in two launches, %.1f MiB, rank %d", KNOB, held / 2**20, launches.rank)
    return guess
