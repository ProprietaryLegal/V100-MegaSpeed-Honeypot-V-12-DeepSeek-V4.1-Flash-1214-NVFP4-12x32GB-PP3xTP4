# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DRAFT5=1: one request's five guesses from the drafter's own kernels (kernels/v41draft5), in one captured graph.

``DraftChain`` starts some thirty launches for its three layers, and the card runs empty between two of them. Here a layer is six:

  attend  the attention, from the half's input to the last matrix;
  settle  the four cards' sum, the hyper-connection step, the next half's input (twice);
  open    the router and, beside it, the first two matrices of the shared expert;
  up      the routed experts' first matrix, still ``DraftChain``'s launch;
  down    the gated products and the second matrices of routed and shared experts.

In front of them ``start``: the last token's embedding and the first hyper-connection step. The other four rows are the same placeholder in every round, so
theirs is done once, at the load. ``start`` lies outside the graph because it is told the round's figures; everything the graph reads keeps its address.

Rounding decides which words are guessed, never which are written: the target checks every guess.
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41draft5_bind as d5
from vllm.models.deepseek_v41.draft_chain import HIDDEN, INNER, ROUTES, ROWS, Balance, Layer, Mix, Packed, ops

logger = init_logger(__name__)

KNOB = "VLLM_V41_DRAFT5"
LOW, WIDE, MID = 1280, d5.HEADS * d5.KEY, 2048  # the attention's inner widths
BLOCKS, KINDS, ARRIVALS = 80, 136, 160  # settle.cu: partial sums; attend.cu: keys a row of scores


def address(name: str, t: Tensor, dtype: torch.dtype, *shape: int) -> int:
    """The address of a buffer that is what a kernel takes it for. Numbers with a point are loaded up to sixteen bytes at a time."""
    to = 16 if dtype.is_floating_point and t.numel() * t.element_size() % 16 == 0 else t.element_size()
    if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous() or t.data_ptr() % to:
        raise ValueError(f"{KNOB}: {name} must be {shape} {dtype}, contiguous and aligned to {to} bytes, not {tuple(t.shape)} {t.dtype}")
    return t.data_ptr()


def _dense(name: str, m: Packed, outputs: int, inputs: int) -> d5.Dense:
    codes, scale = m
    if codes.dtype != torch.uint8 or codes.numel() != outputs * inputs or scale.dtype != torch.uint8 or scale.numel() != outputs * inputs // 1024 or codes.data_ptr() % 16:
        raise ValueError(f"{KNOB}: {name} is no packed matrix of {outputs} x {inputs}: {tuple(codes.shape)} {codes.dtype}, {tuple(scale.shape)} {scale.dtype}")
    return d5.Dense(codes.data_ptr(), scale.data_ptr())


@dataclass(frozen=True)
class Window:
    """Where the five rows stand in a layer's cache. The buffers keep their addresses from round to round."""

    positions: Tensor  # [5]
    slots: Tensor  # [5], negative: no key, no answer
    table: Tensor  # the request's row of the block table
    block: int


@dataclass(frozen=True)
class Embedding:
    """The target's embedding in its packed form, a quarter of the vocabulary on each card, as this card sees them."""

    tables: tuple[int, int, int, int]
    per_card: int


@dataclass(frozen=True)
class First:
    """What the graph reads of a round beside the windows: the rows after the first hyper-connection step, and the figures of the guesses."""

    x: Tensor  # [5, 5120], the first attention's input
    residual: Tensor  # [5, 4, 5120]
    mix: Balance
    anchor: Tensor  # [1], the last token written
    key: Tensor  # [1], the request's stream of draws
    temperature: Tensor  # [1], 0: greedy


class Draft5:
    """The launches and their work space on one card of four."""

    def __init__(self, layers: list[Layer], norm: Tensor, rope: Tensor, embedding: Embedding, bank: Tensor, rank: int, boxes: list[int], library: ct.CDLL) -> None:
        """``bank``: where the draws read which set of scores is this round's (max_coupling.py). ``boxes``: every card's, emptied by its owner."""
        if len(boxes) != d5.CARDS or len(set(boxes)) != d5.CARDS or any(not b or b % 16 for b in boxes):
            raise ValueError(f"{KNOB} needs four aligned shared buffers")
        device = rope.device
        f16, f32, i32, i64 = torch.float16, torch.float32, torch.int32, torch.int64
        new = lambda dtype, *shape: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
        balance = lambda: Balance(new(f32, ROWS, 4), new(f32, ROWS, 4), new(f32, ROWS, 4, 4))  # noqa: E731
        self.library, self.device, self.rank, self.boxes = library, device, rank, boxes
        self.layers, self.norm, self.rope, self.embedding, self.bank = layers, norm, rope, embedding, bank
        self.first = First(new(f16, ROWS, HIDDEN), new(f32, ROWS, 4, HIDDEN), balance(), new(i64, 1), new(i64, 1), new(f32, 1))
        self.start_sums, self.start_arrived, self.one = new(f32, BLOCKS, 32), new(i32, 1), torch.ones(1, dtype=i32, device=device)
        # Between the halves: the next one's input, the residual and its mix, written where they were read.
        self.x, self.residual, self.mix, self.hidden = new(f16, ROWS, HIDDEN), new(f32, ROWS, 4, HIDDEN), balance(), new(f32, ROWS, HIDDEN)
        self.sums, self.arrived = new(f32, BLOCKS, KINDS), new(i32, 1)
        # The attention.
        self.rooms = {"qa": new(f16, ROWS, LOW), "kv": new(f16, ROWS, d5.KEY), "keys": new(f16, ROWS, d5.KEY), "q": new(f16, ROWS, WIDE), "seen": new(f16, ROWS, WIDE), "low": new(f16, ROWS, MID)}  # fmt: skip
        self.turn, self.scores, self.met = new(f32, ROWS, 64), new(f32, ROWS, d5.HEADS, 4, ARRIVALS), new(i32, 1)
        self.part = new(f16, ROWS, HIDDEN)
        # The experts: rows 0 to 14 are the routes', 15 to 19 the shared expert's.
        self.both, self.products = new(f16, ROUTES + ROWS, 2 * INNER), new(f16, ROUTES + ROWS, HIDDEN)
        self.logits, self.probs = new(f32, ROWS, 128), new(f32, ROUTES)
        self.perm, self.groups, self.off, self.count = new(i32, ROUTES), new(i32, ROUTES), new(i32, ROUTES + 1), new(i32, 1)

    def launch(self, name: str, *arguments: object) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        if code := getattr(self.library, f"draft5_{name}")(*arguments, stream):
            raise RuntimeError(f"{KNOB}: {name} on card {self.rank}, CUDA error {code}")

    # ---- the first row
    def start_of(self, row: int, tokens: int, kept: int, key: int, temperature: float, bank: int) -> d5.Start:
        """Row ``row`` from the last of ``kept`` tokens (addresses: int64, int32), and the figures of the round's draws."""
        f32, first, mix = torch.float32, self.first, self.layers[0].attn
        return d5.Start(
            tokens=tokens, kept=kept, table=(ct.c_void_p * d5.CARDS)(*self.embedding.tables), vocab=d5.CARDS * self.embedding.per_card, per_card=self.embedding.per_card,
            fn=address("fn", mix.fn, f32, 24, 4 * HIDDEN), scale=address("scale", mix.scale, f32, 3), base=address("base", mix.base, f32, 24), norm=address("norm", mix.norm, f32, HIDDEN),
            sums=self.start_sums.data_ptr(), arrived=self.start_arrived.data_ptr(), x=first.x[row].data_ptr(), residual=first.residual[row].data_ptr(),
            to=d5.Weights(first.mix.pre[row].data_ptr(), first.mix.post[row].data_ptr(), first.mix.comb[row].data_ptr()),
            anchor=first.anchor.data_ptr(), key=first.key.data_ptr(), temperature=first.temperature.data_ptr(), bank=self.bank.data_ptr(),
            key_is=key, temperature_is=temperature, bank_is=bank,
        )  # fmt: skip

    def start(self, row: int, token: Tensor, key: int = 0, temperature: float = 0.0, bank: int = 0) -> None:
        """A round's first row from its last token [1]; at the load the placeholder's rows."""
        a = d5.Round(start=self.start_of(row, address("token", token, torch.int64, 1), self.one.data_ptr(), key, temperature, bank))
        self.launch("round", a, 0)

    # ---- a layer
    def attend(self, layer: Layer, x: Tensor, at: Window) -> None:
        """``x`` to ``part``: this card's part of the attention's output."""
        f16, f32, i64, cache = torch.float16, torch.float32, torch.int64, layer.window.kv_cache
        if cache.dtype != f16 or cache.stride(0) % 8 or cache.stride(0) < at.block * d5.KEY or cache.data_ptr() % 16:
            raise ValueError(f"{KNOB}: a cache of {tuple(cache.shape)} {cache.dtype} in pages of {at.block}")
        half = WIDE // 2
        a = d5.Attend(
            wq_a=_dense("wq_a", layer.wq_a, LOW, HIDDEN), wkv=_dense("wkv", layer.wkv, d5.KEY, HIDDEN), wq_b=_dense("wq_b", layer.wq_b, WIDE, LOW),
            wo_a=(d5.Dense * 2)(*(_dense("wo_a", m, MID // 2, half) for m in layer.wo_a)), wo_b=_dense("wo_b", layer.wo_b, HIDDEN, MID),
            x=address("x", x, f16, ROWS, HIDDEN), q_norm=address("q_norm", layer.q_norm, f32, LOW), k_norm=address("kv_norm", layer.kv_norm, f32, d5.KEY),
            positions=address("positions", at.positions, i64, ROWS), slots=address("slots", at.slots, i64, ROWS), table=address("table", at.table, torch.int32, at.table.numel()),
            rope=address("rope", self.rope, f32, len(self.rope), 64), length=len(self.rope) - 1, sink=address("sink", layer.sink, f32, d5.HEADS),
            cache=cache.data_ptr(), stride=cache.stride(0), block=at.block, out=self.part.data_ptr(),
            turn=self.turn.data_ptr(), scores=self.scores.data_ptr(), arrived=self.met.data_ptr(), **{name: t.data_ptr() for name, t in self.rooms.items()},
        )  # fmt: skip
        self.launch("attend", a)

    def settle(self, x: Tensor, shared: Tensor | None, before: Tensor, ended: Balance, mix: Mix | None) -> None:
        """The four cards' sum of what a half gives into ``residual``, then the next half's ``x`` and ``mix``. No next one: the collapsed rows into ``hidden``."""
        f16, f32, rows = torch.float16, torch.float32, ROWS if shared is None else ROUTES
        a = d5.Settle(
            box=(ct.c_void_p * d5.CARDS)(*self.boxes), rank=self.rank, x=address("part", x, f16, rows, HIDDEN),
            before=address("residual", before, f32, ROWS, 4, HIDDEN), pre=address("pre", ended.pre, f32, ROWS, 4), post=address("post", ended.post, f32, ROWS, 4),
            comb=address("comb", ended.comb, f32, ROWS, 4, 4), sums=self.sums.data_ptr(), arrived=self.arrived.data_ptr(),
        )  # fmt: skip
        if shared is not None:
            a.shared = address("shared", shared, f16, ROWS, HIDDEN)
        if mix is None:
            a.hidden = self.hidden.data_ptr()
        else:
            a.fn, a.scale, a.base = address("fn", mix.fn, f32, 24, 4 * HIDDEN), address("scale", mix.scale, f32, 3), address("base", mix.base, f32, 24)
            a.norm, a.out, a.residual = address("norm", mix.norm, f32, HIDDEN), self.x.data_ptr(), self.residual.data_ptr()
            a.pre_next, a.post_next, a.comb_next = (t.data_ptr() for t in (self.mix.pre, self.mix.post, self.mix.comb))
        self.launch("settle", a)

    def open(self, layer: Layer, x: Tensor) -> None:
        """The shared expert's gate and up into ``both``, the routes with their shares and their order."""
        f32 = torch.float32
        a = d5.Open(
            shared=(d5.Dense * 2)(*(_dense("the shared expert", m, INNER, HIDDEN) for m in layer.shared_up)), x=address("x", x, torch.float16, ROWS, HIDDEN),
            both=self.both[ROUTES:].data_ptr(), gate=address("gate", layer.gate, f32, 128, HIDDEN), bias=address("bias", layer.bias, f32, 128), logits=self.logits.data_ptr(),
            probs=self.probs.data_ptr(), perm=self.perm.data_ptr(), groups=self.groups.data_ptr(), off=self.off.data_ptr(), count=self.count.data_ptr(),
        )  # fmt: skip
        self.launch("open", a)

    def up(self, layer: Layer, x: Tensor) -> None:
        """The routes' gate and up into ``both``."""
        ops().expert(False, x, *layer.up, self.perm, self.groups, self.off, self.both[:ROUTES])

    def down(self, layer: Layer) -> None:
        """``both`` to ``products``: what the routed and the shared experts give."""
        code, scale, factor = layer.down
        experts, u8 = factor.numel(), torch.uint8
        if code.dtype != u8 or code.numel() != experts * HIDDEN * INNER // 2 or scale.dtype != u8 or scale.numel() != experts * HIDDEN * INNER // 32 or code.data_ptr() % 8:
            raise ValueError(f"{KNOB}: the routed experts are no packed matrices: {tuple(code.shape)} {code.dtype}, {tuple(scale.shape)} {scale.dtype}")
        a = d5.Down(
            both=self.both.data_ptr(), weight=self.probs.data_ptr(), perm=self.perm.data_ptr(), ids=self.groups.data_ptr(), off=self.off.data_ptr(),
            code=code.data_ptr(), scale=scale.data_ptr(), factor=address("factor", factor, torch.float32, experts),
            shared=_dense("the shared expert", layer.shared_down, HIDDEN, INNER), out=self.products.data_ptr(),
        )  # fmt: skip
        self.launch("down", a)

    def __call__(self, windows: list[Window]) -> Tensor:
        """The three layers behind ``first``: [5, 5120] FP32, the collapsed rows before the last norm."""
        x, before, mix = self.first.x, self.first.residual, self.first.mix
        for i, (layer, at) in enumerate(zip(self.layers, windows, strict=True)):
            self.attend(layer, x, at)
            self.settle(self.part, None, before, mix, layer.ffn)
            x, before, mix = self.x, self.residual, self.mix
            self.open(layer, x)
            self.up(layer, x)
            self.down(layer)
            self.settle(self.products[:ROUTES], self.products[ROUTES:], before, mix, self.layers[i + 1].attn if i + 1 < len(self.layers) else None)
        return self.hidden


Picks = Callable[..., Tensor]
Guess = Callable[[Tensor, Tensor, Tensor], None]


class DraftRound:
    """The graph: the three layers, the last norm, the head and the five picks, written where the runner reads the guesses."""

    def __init__(self, launches: Draft5, picks: Picks, scale: float, windows: list[Window], predicted: Tensor, guesses: Tensor, guess: Guess | None = None) -> None:
        """``picks(hidden, anchor[, temperature, key, positions, scale], out=)``. ``predicted`` [5]: the positions of the tokens the rows guess.
        ``guess(hidden, predicted, out)`` (guess6.py) stands for the picks; it sees by the temperature whether it is to draw, so one graph does for both."""
        self.launches, self.picks, self.scale, self.windows, self.predicted, self.guesses, self.guess = launches, picks, scale, windows, predicted, guesses, guess
        self.graphs: dict[bool, torch.cuda.CUDAGraph] = {}  # by whether the picks draw

    def _forward(self, drawn: bool) -> None:
        rows, first = self.launches(self.windows), self.launches.first
        if self.guess is not None:
            self.guess(rows, self.predicted, self.guesses)
            return
        figures = (first.temperature, first.key, self.predicted, self.scale) if drawn else ()
        self.picks(rows, first.anchor, *figures, out=self.guesses)

    def __call__(self, drawn: bool) -> None:
        """The guesses behind the row that ``start`` has just written."""
        drawn &= self.guess is None
        if drawn not in self.graphs:
            self.graphs[drawn] = self._captured(drawn)
        self.graphs[drawn].replay()

    def _captured(self, drawn: bool) -> torch.cuda.CUDAGraph:
        from vllm.distributed import graph_capture
        from vllm.platforms import current_platform

        self._forward(drawn)  # once outside: what is made at the first call must not lie in the graph's memory
        torch.accelerator.synchronize(self.guesses.device)
        graph = torch.cuda.CUDAGraph()
        with graph_capture(device=self.guesses.device) as context, torch.cuda.graph(graph, pool=current_platform.get_global_graph_pool(), stream=context.stream):
            self._forward(drawn)
        what = "guesses" if self.guess is not None else "drawn guesses" if drawn else "greedy guesses"
        logger.info("%s ran: three draft layers, head and five %s in one graph, card %d", KNOB, what, self.launches.rank)
        return graph


def build(layers: list[Layer], norm: Tensor, rope: Tensor, embedding: torch.nn.Module, bank: Tensor, placeholder: int) -> Draft5:
    """Collective, once per last-stage worker, after the draft chain, which has checked cards and group. ``placeholder``: the token of rows 1 to 4."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.models.deepseek_v41.open6 import embedding_tables

    group, library = get_tp_group(), d5.library()
    rows, tables = embedding_tables(group, embedding, library.draft5_share)
    if not 0 <= placeholder < d5.CARDS * len(rows):
        raise ValueError(f"{KNOB}: the placeholder {placeholder} is no token")
    boxes = [int(b) for b in CustomAllreduce.create_shared_buffer(d5.SETTLE_BOX, group=group.cpu_group)]
    ops().mailbox_reset(boxes[group.rank_in_group], d5.SETTLE_BOX)
    group.barrier()  # nobody may write into a box before its owner has emptied it
    launches = Draft5(layers, norm, rope, Embedding(tuple(tables), len(rows)), bank, group.rank_in_group, boxes, library)
    for row in range(1, ROWS):
        launches.start(row, torch.full((1,), placeholder, dtype=torch.int64, device=rope.device))
    logger.info("%s=1 active: the drafter's round on v41draft5, rank %d", KNOB, launches.rank)
    return launches
