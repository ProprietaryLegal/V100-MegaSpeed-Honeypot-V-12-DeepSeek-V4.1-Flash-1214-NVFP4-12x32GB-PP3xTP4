# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the two ends of VLLM_V41_READ_HALF in the order in read_half.Step.

X makes each question from its own rows and keeps the state for the next
chunk. The model can suspend the current piece until its answer is due.
P keeps X's attention matrices and mirrors the two sources it needs.

Post a receive only where the bytes are consumed. A landing stream and a
compute stream may share a hardware queue. A wait ahead of the work that
would satisfy it stalls both boards.
"""

from __future__ import annotations

import copy
import ctypes as ct
import time
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeVar

import torch
from torch import Tensor, nn

from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.model_executor.kernels import v41_index_push
from vllm.model_executor.kernels.v41_wait import WAIT_SECONDS

from . import prompt_cache, read_half, run_ahead
from .attention_ops import WINDOW_RING, insert_window_ring
from .cache import V41CacheMetadata
from .kv_pack import C_ROW, I_ROW
from .model import V41Attention, _PrefillRows, _rows_exchange, _SharedAttention
from .read_half import (
    ANSWER_BYTES,
    CHUNK,
    HIDDEN,
    INDEX_HEADS,
    KNOB,
    QUERY,
    RATIO,
    SERVED,
    SHARE,
    SOURCES,
    STAGES,
    THIRDS,
    WINDOW,
    WINDOW_ROWS,
    Fault,
)
from .step_rope import StepRope

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41_rows_exchange import RowsExchange
    from vllm.v1.worker.gpu.v41_bulk import Moved

    from .model import DeepseekV41Model, _OwnRows
    from .parts import Parts

if (C_ROW, I_ROW, WINDOW_RING) != (
    read_half.ROW_BYTES,
    read_half.KEY_BYTES,
    WINDOW_ROWS,
):
    raise RuntimeError(f"{KNOB} was planned for other row, key or window sizes")

_T = TypeVar("_T")
_Module = TypeVar("_Module", bound=nn.Module)
_LINE: Final = 256
Question = tuple[int, int]  # a chunk's first row, a layer


class Sends(Protocol):
    """One way to the partner card; BulkSend in a server."""

    def __call__(self, tensors: Sequence[Tensor]) -> Moved: ...


class Takes(Protocol):
    """Its other end, in the order of the sends; BulkTake in a server. ``out`` is filled
    in the order of the caller's stream."""

    def __call__(self, out: Sequence[Tensor]) -> None: ...


class Outbox:
    """Messages wait here for their way, so that what they were copied from can go."""

    PLACES: Final = 3

    def __init__(self, way: Sends, sizes: Sequence[int], device: torch.device) -> None:
        room = sum(-(-size // _LINE) * _LINE for size in sizes)
        self.way = way
        self.places = [
            torch.empty(room, dtype=torch.uint8, device=device)
            for _ in range(self.PLACES)
        ]
        self.moving: list[Moved | None] = [None] * self.PLACES
        self.next = 0

    def send(self, fields: Sequence[Tensor]) -> None:
        place, before = self.places[self.next], self.moving[self.next]
        if before is not None:
            before.wait()  # the card's stream, not the host
        copies, at = [], 0
        for field in fields:
            size = field.numel() * field.element_size()
            copies.append(
                place[at : at + size].view(field.dtype).view(field.shape).copy_(field)
            )
            at += -(-size // _LINE) * _LINE
        self.moving[self.next] = self.way(copies)
        self.next = (self.next + 1) % self.PLACES

    def close(self) -> None:
        """Waits until every message has left the card. (A copy waits for the other
        board, which may be gone.)"""
        until = time.monotonic() + WAIT_SECONDS
        while not all(moved is None or moved.is_completed() for moved in self.moving):
            if time.monotonic() > until:
                raise RuntimeError(
                    f"{KNOB}: a message has not left the card in {WAIT_SECONDS} s"
                )
            time.sleep(1e-3)


def _rows(pairs: range) -> slice:
    return slice(pairs.start, pairs.stop)


# ---- the matrices

_PLANES: Final = ("codes", "segment_high", "stats")
_PROJECTIONS: Final = ("wq_b", "wo_a", "wo_b")
# A layer that also has one of these multiplies with it, before it looks at the planes
# above.
_OTHER_FORMS: Final = (
    "gguf_dmv_operands",
    "gguf_dmvq_records",
    "gguf_qkvz_weights",
    "gguf_qkv_weights",
    "gguf_small_output_records",
    "gguf_native_linear_records",
)
# What only a round's few rows use.
_SMALL_STEPS: Final = (
    "v41_small_m",
    "v41_small_m_peer",
    "v41_group_runners",
    "v41_group_merged",
)


def _projection(linear: nn.Module) -> nn.Module:
    other = [name for name in _OTHER_FORMS if hasattr(linear, name)]
    if other:
        raise Fault(
            f"{KNOB}: a dense layer multiplies with {other}, not with its "
            "canonical planes"
        )
    (projection,) = linear.gguf_tm_projections
    return projection


def _prepared(linear: nn.Module) -> nn.Module | None:
    """The state that holds the index queries' matrix in the dense library's own form,
    if a whole chunk is multiplied
    by that one (kernels/linear/sm70_dense.py); else the plain matrix is what counts."""
    state = linear._modules.get("_sm70_dense_state")
    if state is None or not getattr(state, "_sm70_f16_prepared", False):
        return None
    most = state._sm70_f16_max_m
    return state if most is None or most >= CHUNK else None


def matrices(attention: V41Attention) -> list[Tensor]:
    """The matrices of a layer's served half, always in this order."""
    own = [
        getattr(_projection(getattr(attention, name)), plane)
        for name in _PROJECTIONS
        for plane in _PLANES
    ]
    own.append(attention.attn_sink)
    if hasattr(attention, "indexer"):
        linear = attention.indexer.wq_b
        state = _prepared(linear)
        own.append(linear.weight if state is None else state._sm70_f16_tm_weight)
    return [t.data for t in own]


def describe(attention: V41Attention) -> tuple[object, ...]:
    """What must be the same on both boards for one layer's kernels to run another's
    matrices."""
    forms: list[object] = []
    for name in _PROJECTIONS:
        p = _projection(getattr(attention, name))
        forms.append(
            (
                name,
                p.segment_format,
                p.gguf_tm_k_ld,
                p.gguf_tm_q_ld,
                p.logical_output_size,
                tuple(p.kernel.config.partition_weight_shape),
            )
        )
    if hasattr(attention, "indexer"):
        state = _prepared(attention.indexer.wq_b)
        forms.append(("indexer.wq_b", None if state is None else state._sm70_f16_k_ld))
    return (*forms, tuple((tuple(t.shape), str(t.dtype)) for t in matrices(attention)))


@dataclass(frozen=True)
class About:
    """What a card of the last board must have of its partner on the first, once, as the
    server starts."""

    forms: dict[int, tuple[object, ...]]  # ``describe`` of every served layer
    matrices: dict[int, list[Tensor]]
    orders: tuple[int, ...]  # in which the first board's four cards add, piece by piece

    @classmethod
    def of(cls, model: DeepseekV41Model) -> About:
        attention = {layer: model.layers[layer].attn for layer in SERVED}
        return cls(
            {layer: describe(a) for layer, a in attention.items()},
            {layer: [t.cpu() for t in matrices(a)] for layer, a in attention.items()},
            tuple(_exchange().orders),
        )


def _exchange() -> RowsExchange:
    exchange = _rows_exchange()
    if exchange is None:
        raise Fault(f"{KNOB} needs VLLM_V41_ROWS_EXCHANGE")
    return exchange


# ---- the first board


@dataclass(frozen=True)
class _Received(read_half.Sum):
    part: slice
    rows: Tensor

    def __getitem__(self, part: slice) -> Tensor:
        if part != self.part:
            raise Fault(
                f"{KNOB}: rows {part} of a sum of which this card has {self.part}"
            )
        return self.rows


class Answers:
    """The sums on their way back, in the order of the questions."""

    def __init__(self, way: Takes, device: torch.device) -> None:
        self.way, self.device = way, device
        self.due: deque[Question] = deque()

    def expect(self, question: Question) -> None:
        self.due.append(question)

    def take(self, question: Question) -> Tensor:
        if not self.due or self.due[0] != question:
            raise Fault(
                f"{KNOB}: the answer to {question} is wanted, on their way "
                f"are {list(self.due)}"
            )
        self.due.popleft()
        rows = torch.empty(SHARE, HIDDEN, dtype=torch.float16, device=self.device)
        self.way([rows])
        return rows


@dataclass(frozen=True)
class _Answer(read_half.Promised):
    answers: Answers
    question: Question
    part: slice

    def take(self) -> _Received:
        return _Received(self.part, self.answers.take(self.question))


class _FarChunk(read_half.Far):
    """One chunk while the first board runs it."""

    def __init__(self, board: FirstBoard, start: int, opens: bool) -> None:
        self.board, self.start, self.opens = board, start, opens
        self.asked: list[int] = []
        # This card's last window rows of every served layer: on the last card those of
        # the chunk.
        shape = (len(SERVED), WINDOW_ROWS, WINDOW)
        self.tails = torch.empty(shape, dtype=torch.float16, device=board.device)
        self.behind: tuple[Tensor, Tensor] | None = None

    def begin(self) -> None:
        self.board.model.hash_state.commit(self.board.count)
        if self.opens:
            self.board.open(self.start)

    def serves(self, layer: int) -> bool:
        return layer in SERVED

    def ask(
        self,
        attention: V41Attention,
        x: Tensor | _OwnRows,
        positions: Tensor,
        table: Tensor,
    ) -> _Answer:
        board, layer, shared = self.board, attention.layer, attention.shared
        rows, query, window = attention._window_share(x, positions, table)
        # The query can cross to P while X prepares the new keys and values.
        # Both messages precede the one answer, even with only one chunk.
        board.outbox.send([query, window])
        if layer in SOURCES:
            store, new = shared.store, _rows(read_half.pairs(self.start))
            weights = attention.indexer.weights_proj(x)
            attention._keep_rows(x, positions, shared.valid, table, store)
            board.outbox.send([weights, store.index[layer][new], store.hot[layer][new]])
            attention.compressor.state.commit(
                board.count
            )  # the chat's next chunk is next at this layer
        board.answers.expect((self.start, layer))
        self.tails[layer - SERVED.start].copy_(window[-WINDOW_ROWS:])
        self.asked.append(layer)
        self.behind = positions[-WINDOW_ROWS:], shared.valid[-WINDOW_ROWS:]
        return _Answer(board.answers, (self.start, layer), rows.part)

    def close(self) -> None:
        if (
            self.behind is None
            or self.asked != list(SERVED)
            or any(start == self.start for start, _ in self.board.answers.due)
        ):
            raise Fault(
                f"{KNOB}: the chunk from row {self.start} ends, asked "
                f"{self.asked}, still due {list(self.board.answers.due)}"
            )
        tails = tensor_model_parallel_all_gather(self.tails[None], dim=0)[-1]
        for layer, tail in zip(SERVED, tails, strict=True):
            insert_window_ring(
                self.board.model.layers[layer].attn.window_ring, tail, *self.behind
            )


class FirstBoard(read_half.First):
    def __init__(self, model: DeepseekV41Model, out: Sends, into: Takes) -> None:
        self.model, self.device = model, model.window_rope.device
        self.outbox = Outbox(out, read_half.largest(), self.device)
        self.answers = Answers(into, self.device)
        self.count = torch.full((1,), CHUNK, dtype=torch.int64, device=self.device)

    @contextmanager
    def step(self, step: read_half.Step) -> Iterator[None]:
        exchange = _exchange()
        exchange.open(CHUNK)
        yield
        exchange.close(sum(read_half.sums(piece) for _, piece in step.turns()))

    def parts(self, start: int, opens: bool, forward: Parts[_T]) -> Parts[_T]:
        shared = self.model._v41_shared
        shared.far = _FarChunk(self, start, opens)
        try:
            with run_ahead.Lane(CHUNK, start + CHUNK).turn():
                return (yield from forward)
        finally:
            shared.far = None

    def open(self, start: int) -> None:
        """Before the first question of a run: the chat is bound, and no chunk of it is
        under way."""
        model, store = self.model, self.model._v41_shared.store
        for message in read_half.opening(start):
            match message:
                case read_half.Windows():
                    self.outbox.send(
                        [model.layers[layer].attn.window_ring for layer in SERVED]
                    )
                case read_half.Before(source=source, pairs=some):
                    self.outbox.send(
                        [
                            store.index[source][_rows(some)],
                            store.hot[source][_rows(some)],
                        ]
                    )

    def close(self) -> None:
        self.outbox.close()


# ---- the last board

# Layers of the last board whose modules the served ones are copied from: one without an
# index of its own, one with.
_TEMPLATES: Final = (sum(STAGES[:2]) + 1, sum(STAGES[:2]) + 4)


def _twin(module: _Module, without: tuple[str, ...] = ()) -> _Module:
    """A module of its own around the same parts, so that some can be exchanged."""
    twin = copy.copy(module)
    for registry in ("_parameters", "_buffers", "_modules"):
        twin.__dict__[registry] = {
            k: v for k, v in module.__dict__[registry].items() if k not in without
        }
    for name in without:
        twin.__dict__.pop(name, None)
    return twin


@dataclass(frozen=True)
class _Asked:
    """An attention's input as the last board has it: what the first one made of it."""

    query: Tensor
    window: Tensor
    weights: Tensor | None

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.query), HIDDEN

    @property
    def dtype(self) -> torch.dtype:
        return self.query.dtype

    @property
    def is_cuda(self) -> bool:
        return self.query.is_cuda


class _Weights(nn.Module):
    """In the place of a source's index weights: they came over."""

    def forward(self, x: _Asked) -> Tensor:
        if x.weights is None:
            raise Fault(f"{KNOB}: an index selection without its weights")
        return x.weights


class TwinAttention(V41Attention):
    """The served half of a layer of the first board, on the last. All but the matrices,
    the layer's number and its
    window is the template's, a layer of the last board."""

    def __init__(
        self,
        template: V41Attention,
        indexer: nn.Module | None,
        layer: int,
        ratio: int,
        shared: _SharedAttention,
    ) -> None:
        for name, value in _twin(template).__dict__.items():
            self.__dict__[name] = value
        self.layer, self.ratio, self.shared = layer, ratio, shared
        source = read_half.source(layer)
        self.source = -1 if source is None else source
        self.ring_window, self.anchor_ring, self.export_rows, self.keys6 = (
            True,
            False,
            False,
            None,
        )
        for name in _PROJECTIONS:
            linear = _twin(getattr(template, name), _SMALL_STEPS)
            linear.gguf_tm_projections = nn.ModuleList([_twin(_projection(linear))])
            setattr(self, name, linear)
        self._modules.pop("indexer", None)
        if indexer is not None:
            own = _twin(indexer, ("wk", "k_norm", "k_cache"))
            linear, state = _twin(indexer.wq_b), _prepared(indexer.wq_b)
            if state is None:
                linear._modules.pop(
                    "_sm70_dense_state", None
                )  # it would do nothing at this size
            else:
                linear._modules["_sm70_dense_state"] = _twin(state)
            own.wq_b, own.weights_proj = linear, _Weights()
            self.indexer = own

    def hold(self, tensors: Sequence[Tensor], ring: Tensor) -> None:
        """The served layer's matrices, in the order of ``matrices``, and a place for
        its window."""
        left = deque(tensors)
        for name in _PROJECTIONS:
            projection = _projection(getattr(self, name))
            for plane in _PLANES:
                projection._parameters[plane] = nn.Parameter(
                    left.popleft(), requires_grad=False
                )
        self._parameters["attn_sink"] = nn.Parameter(
            left.popleft(), requires_grad=False
        )
        if hasattr(self, "indexer"):
            linear = self.indexer.wq_b
            state = _prepared(linear)
            if state is None:
                linear._parameters["weight"] = nn.Parameter(
                    left.popleft(), requires_grad=False
                )
            else:  # its multiply reads this form alone
                state._buffers["_sm70_f16_tm_weight"] = left.popleft()
        if left:
            raise Fault(f"{KNOB}: layer {self.layer} has {len(left)} matrices too many")
        self._buffers["window_ring"] = ring

    def _window_rows(
        self, x: object, positions: Tensor, table: Tensor, *, window_only: bool = False
    ) -> tuple[Tensor, Tensor]:
        if not isinstance(x, _Asked) or window_only:
            raise Fault(
                f"{KNOB}: layer {self.layer} answers what the first board "
                "asks and nothing else"
            )
        return x.query, x.window


class Mirror:
    """The first board's sources as an attention wants a store: the rows and keys of the
    chat that is read. Its tables
    have the store's shapes; only the prompt's rows are there, and no launch reads
    another."""

    staging = None
    index_bank = None

    def __init__(self, max_len: int, device: torch.device) -> None:
        rows = max_len // RATIO
        self.max_len = max_len
        self.sources = {s: RATIO for s in SOURCES}
        self.hot_rows = {s: rows for s in SOURCES}
        self.rows = {s: rows + 1 for s in SOURCES}
        self.hot = {
            s: torch.zeros(rows, C_ROW, dtype=torch.uint8, device=device)
            for s in SOURCES
        }
        self.index = {
            s: torch.zeros(rows + 1, I_ROW, dtype=torch.uint8, device=device)
            for s in SOURCES
        }


@dataclass
class _Aside:
    """A chunk of the first board while its attentions are made here."""

    positions: Tensor
    angles: Tensor
    clock: run_ahead.Lane
    topk: Tensor | None = None  # the rows its last source picked


class LastBoard(read_half.Last):
    def __init__(
        self, model: DeepseekV41Model, out: Sends, into: Takes, first: About
    ) -> None:
        self.model, self.into, self.device = model, into, model.window_rope.device
        self.rows = _PrefillRows.split(CHUNK)
        self.orders = (ct.c_uint8 * len(first.orders))(*first.orders)
        self.shared = _SharedAttention(side=False)
        self.mirror = self.shared.store = Mirror(
            model._v41_shared.store.max_len, self.device
        )
        self.shared.valid = torch.ones(CHUNK, dtype=torch.bool, device=self.device)
        # The served layers read their windows from their rings; of the pages only the
        # names are asked.
        pages = torch.full((1, 1), -1, dtype=torch.int32, device=self.device)
        self.shared.metadata = V41CacheMetadata(
            pages,
            self.shared.valid,
            self.shared.valid[:1],
            model.vllm_config.cache_config.block_size,
        )
        plain, indexed = (model.layers[i].attn for i in _TEMPLATES)
        self.twins: dict[int, TwinAttention] = {}
        for layer in SERVED:
            index = indexed.indexer if layer in SOURCES else None
            twin = TwinAttention(
                plain, index, layer, model.config.compress_ratios[layer], self.shared
            )
            if describe(twin) != first.forms[layer]:
                raise Fault(
                    f"{KNOB}: layer {layer}'s matrices are "
                    f"{first.forms[layer]}, this board's kernels take {describe(twin)}"
                )
            ring = torch.zeros(
                WINDOW_ROWS, WINDOW, dtype=torch.float16, device=self.device
            )
            twin.hold([t.to(self.device) for t in first.matrices[layer]], ring)
            self.twins[layer] = twin
        prompt_cache.keep(
            [
                _projection(getattr(t, name)).codes
                for t in self.twins.values()
                for name in ("wq_b", "wo_b")
            ]
        )
        self.outbox = Outbox(out, [ANSWER_BYTES], self.device)
        self.ropes = [StepRope(self.device) for _ in range(THIRDS)]
        self.chunks: dict[int, _Aside] = {}

    def help(self, step: read_half.Step) -> None:
        if step.opens:
            self._open(step.starts[0])
        turns = [(start, read_half.asked(piece)) for start, piece in step.turns()]
        with self._adding_as_the_first_board(
            sum(layer is not None for _, layer in turns)
        ):
            for start, layer in turns:
                if layer is not None:
                    self._answer(start, layer)

    def _open(self, start: int) -> None:
        if self.chunks:
            raise Fault(
                f"{KNOB}: a run opens at row {start} while the chunks from "
                f"{list(self.chunks)} are asked for"
            )
        mirror = self.mirror
        for message in read_half.opening(start):
            match message:
                case read_half.Windows():
                    self.into([twin.window_ring for twin in self.twins.values()])
                case read_half.Before(source=source, pairs=some):
                    self.into(
                        [
                            mirror.index[source][_rows(some)],
                            mirror.hot[source][_rows(some)],
                        ]
                    )

    @contextmanager
    def _adding_as_the_first_board(self, sums: int) -> Iterator[None]:
        """NCCL's order of adding is a board's own. A chunk of this board may wait
        between two layers, its exchange open."""
        exchange, push = _exchange(), v41_index_push.active()
        if push is None or push.long is None:
            raise Fault(f"{KNOB} needs VLLM_V41_INDEX_PUSH and VLLM_V41_INDEX_LONG")
        kept = exchange.orders, exchange.rows, exchange.sums, push.long.orders
        exchange.orders = push.long.orders = self.orders
        exchange.rows = 0
        try:
            exchange.open(CHUNK)
            yield
            exchange.close(sums)
        finally:
            exchange.orders, exchange.rows, exchange.sums, push.long.orders = kept

    def _begin(self, start: int) -> _Aside:
        rope = self.ropes[start // CHUNK % THIRDS]
        positions = torch.arange(
            start, start + CHUNK, dtype=torch.int64, device=self.device
        )
        rope.fill(positions, self.model.window_rope, self.model.compressed_rope)
        return _Aside(positions, rope.angles, run_ahead.Lane(CHUNK, start + CHUNK))

    def _answer(self, start: int, layer: int) -> None:
        def new(rows: int, width: int) -> Tensor:
            return torch.empty(rows, width, dtype=torch.float16, device=self.device)

        if layer == SERVED.start:
            self.chunks[start] = self._begin(start)
        chunk, twin, shared, rows = (
            self.chunks[start],
            self.twins[layer],
            self.shared,
            self.rows,
        )
        query, window = new(SHARE, QUERY), new(SHARE, WINDOW)
        self.into([query, window])
        gathered = rows.gather(query), rows.gather(window)
        weights = None
        if layer in SOURCES:
            pairs, weights = _rows(read_half.pairs(start)), new(CHUNK, INDEX_HEADS)
            self.into(
                [
                    weights,
                    self.mirror.index[layer][pairs],
                    self.mirror.hot[layer][pairs],
                ]
            )
        x = _Asked(*gathered, weights)
        shared.angles, shared.topk = chunk.angles, chunk.topk
        table = self.model.compressed_rope if twin.ratio else self.model.window_rope
        with chunk.clock.turn():
            y = twin(x, chunk.positions, table)
        chunk.topk, shared.topk = shared.topk, None
        self.outbox.send([y[rows.part]])
        if layer == SERVED[-1]:
            del self.chunks[start]

    def close(self) -> None:
        self.outbox.close()
