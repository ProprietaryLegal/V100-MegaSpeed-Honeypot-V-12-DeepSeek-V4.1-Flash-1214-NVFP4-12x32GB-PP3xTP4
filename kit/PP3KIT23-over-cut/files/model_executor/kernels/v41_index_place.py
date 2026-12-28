# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PLACE: a prompt step's index search dealt by place.

Every card holds all index keys. Until now each scored all of them with its own
eight heads and the four partial scores of a row and key met at the card that
picks that row's keys. Here the cards first exchange their questions (560 bytes
a row); then each scores a quarter of the places with all 32 heads, adds the
four partials in registers in the order today's sum adds them, and writes the
finished scores into the box of the card that picks. So a card's box is its
score table: no partials over the links, no launch that adds them, no wait of
one card for another inside a launch, and no rows left to today's way because
they make no four quarters.

Same products, same roundings, same order of the last sum: the same bits.
Today's sum is the engine's own (whole tiles under 8 MiB), or NCCL's: from 8
MiB on, and for a last tile whose numbers are no whole packs of eight. NCCL
adds in the pieces that VLLM_V41_ROWS_EXCHANGE learned; attach() asks NCCL once
that this holds for two such short sums as well. Only shorter ones than those
(a last tile of one to fifteen rows, by the width) stay with today's way.

The score tables use INDEX_PUSH's boxes after their flag region. The picker
reads the padded stride directly and supports up to 524,288 keys.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    from .v41_index_push import IndexPush

logger = init_logger(__name__)

KNOB: Final = "VLLM_V41_INDEX_PLACE"
CARDS: Final = 4
KEY_BYTES: Final = 68
ASK_BYTES: Final = 560
LINE: Final = 64  # keys a warp scores at once; the tables' rows are whole lines
TILE: Final = 32  # a tile is a multiple of this
MIN_ROWS: Final = 16
MIN_KEYS: Final = 8192
MAX_KEYS: Final = 524288
MAX_ROWS: Final = 4096
FLAGS: Final = 262144  # the box's first bytes are INDEX_PUSH's flags
SHORT: Final = (
    512 * 1024
)  # numbers from which NCCL adds an uneven sum in the learned pieces
_LIBRARY: Final = Path(__file__).with_name("v41place.so")


def measured(rows: int, width: int, tile: int, ratio: int) -> bool:
    """Winning intervals in the 1214 PP3 whole-layer replay, December 28.

    Count padded queries. Keep the original 19 wins at 126,852–130,000
    keys. Ratio two and short multiples of 256 had no reliable advantage.
    At the lengths of follow-ups, 31/36 cases cleared the off spread in all
    five pairs of 16 calls. The first off lap was discarded. The prefix
    repeated 4,092 captured keys. Y is the second board, P the third. Median
    savings in ms for 465 rows on Y/P and for 900/2,588 rows on each were

        keys     465 Y/P     Y900   P516   Y2588  P540
        40000   1.08/1.09     .03   -.20     .40  -.33
        65000   1.65/1.69    -.06    .20     .63   .19
        90000    .45/ .42     .85    .72    1.08   .72
       180000   1.06/1.00     .18    .29    2.05   .06
       262000   1.76/1.67    1.68   1.54    2.96  1.63
       400000   5.85/5.89    7.54   5.76   17.93  6.02

    P keeps 512 plus the tile offset. Require both P sizes for its band.
    At 180,000 P540 lost a lap, so the band stops at the prior 130,000
    measurement and resumes at 262,000. Y900 first won at 90,000.
    """
    if not (
        ratio == 1
        and tile == TILE
        and 40_000 <= width <= 400_000
        and 128 <= rows <= 2588
        and rows not in (256, 512, 768)
    ):
        return False
    if 465 < rows <= 540:
        return 65_000 <= width <= 130_000 or width >= 262_000
    if 540 < rows <= 900:
        return width >= 90_000
    return True


def last_rows(rows: int, width: int, tile: int) -> int:
    """Keep a short uneven last tile in the original NCCL path."""
    rest = rows % tile
    numbers = rest * width
    return rows - rest if numbers % 8 and numbers < SHORT else rows


def groups(rows: int, stride: int, room: int) -> list[tuple[int, int, int]]:
    """(first row, rows, rows a card picks), each group as large as a box allows."""
    most = room // (stride * 2) // 8 * 8 * CARDS
    if most < 8 * CARDS:
        raise ValueError(
            f"{KNOB}: a box of {room} bytes holds no eight rows of {stride} keys"
        )
    # equal groups: a small last one would leave the cards idle
    count = -(-rows // most)
    size = -(-rows // count // (8 * CARDS)) * 8 * CARDS
    return [
        (a, min(size, rows - a), -(-min(size, rows - a) // (8 * CARDS)) * 8)
        for a in range(0, rows, size)
    ]


class Kernels:
    """The exported SM70 functions, also used by the single-card checker."""

    def __init__(self, library: Path = _LIBRARY) -> None:
        expected = library.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{KNOB} library digest mismatch at {library}")
        lib, p, i = ct.CDLL(str(library)), ct.c_void_p, ct.c_int
        self._ask, self._score, self._pick, self._words = (
            lib.v41place_ask,
            lib.v41place_score,
            lib.v41place_pick,
            lib.v41place_pick_words,
        )
        self._ask.argtypes = [p, p, p, i, p, p]
        self._score.argtypes = [
            p,
            p,
            p,
            ct.c_int64,
            i,
            i,
            i,
            i,
            i,
            i,
            i,
            i,
            i,
            ct.c_int64,
            p,
            p,
        ]
        self._pick.argtypes = [p, p, p, p, p, i, i, i, i, p]
        if lib.v41place_ask_bytes() != ASK_BYTES:
            raise ValueError(f"{KNOB}: wrong number of bytes per question")

    def _done(self, code: int, what: str) -> None:
        if code:
            raise RuntimeError(f"{KNOB}: {what} failed with CUDA {code}")

    def _topk(
        self, out: Tensor, scores: Tensor, positions: Tensor, valid: Tensor, ratio: int
    ) -> None:
        """index_topk's own terms, by the library's picker."""
        rows, width = scores.shape
        work = torch.empty(
            self._words(rows, width), dtype=torch.int32, device=out.device
        )
        code = self._pick(
            scores.data_ptr(),
            positions.data_ptr(),
            valid.data_ptr(),
            out.data_ptr(),
            work.data_ptr(),
            rows,
            width,
            scores.stride(0),
            ratio,
            torch.cuda.current_stream(out.device).cuda_stream,
        )
        self._done(code, f"the pick of {rows} rows, {width} keys")


class IndexPlace(Kernels):
    def __init__(
        self,
        push: IndexPush,
        comm: PyNcclCommunicator,
        orders: Sequence[int],
        check: bool,
        room: int,
        library: Path = _LIBRARY,
    ) -> None:
        if len(orders) != 48:
            raise ValueError(f"{KNOB}: {len(orders)} orders for NCCL's 48 pieces")
        super().__init__(library)
        p = ct.c_void_p
        self.rank, self.comm, self.check, self.room = push.rank, comm, check, room
        self.largest_sum = push.largest_sum
        self.orders = (ct.c_uint8 * 48)(*orders)
        self.boxes = (p * CARDS)(*(b + FLAGS for b in push.boxes))
        # Explicit CPU storage keeps the status pinnable in a CUDA context.
        self.status = torch.zeros(1, dtype=torch.int32, device="cpu").pin_memory()
        self.one = torch.zeros(1, dtype=torch.int32, device=comm.device)
        self.four = torch.zeros(CARDS, dtype=torch.int32, device=comm.device)

    def takes(
        self, rows: int, width: int, keys: Tensor, tile: int, ratio: int, top_k: int
    ) -> bool:
        return (
            MIN_ROWS <= rows <= MAX_ROWS
            and MIN_KEYS <= width <= MAX_KEYS
            and not (
                rows == 256 and width <= 1 << 18
            )  # One full tile won at 256 rows in an earlier build of ours.
            and keys.dtype == torch.uint8
            and keys.shape[1:] == (KEY_BYTES,)
            and tile >= TILE
            and tile % TILE == 0
            and tile * width <= 1 << 25
            and ratio in (1, 2)
            and top_k == 512
        )

    def check_status(self) -> None:
        if int(self.status[0]):
            raise RuntimeError(
                f"{KNOB}: a question of an earlier step was no E2M1 number"
            )

    def select(
        self,
        result: Tensor,
        q: Tensor,
        weights: Tensor,
        keys: Tensor,
        live: int,
        positions: Tensor,
        valid: Tensor,
        ratio: int,
        tile: int,
        today: Callable[[int, int], Tensor],
    ) -> int:
        """Fill the prefix whose reductions are known. Return its length."""
        self.check_status()
        tokens = len(q)
        if (
            q.shape != (tokens, 8, 128)
            or weights.shape != (tokens, 8)
            or weights.dtype != torch.float16
            or q.dtype != torch.float16
            or keys.dtype != torch.uint8
            or keys.shape[1:] != (KEY_BYTES,)
            or not 0 <= live <= len(keys)
            or result.shape != (tokens, 512)
            or result.dtype != torch.int32
            or positions.shape != (tokens,)
            or valid.shape != (tokens,)
            or positions.dtype not in (torch.int32, torch.int64)
            or valid.dtype != torch.bool
            or any(
                t.device != self.one.device
                for t in (q, weights, keys, result, positions, valid)
            )
            or not all(t.is_contiguous() for t in (q, weights, keys, result))
        ):
            details = [
                (tuple(t.shape), t.dtype, t.device, t.stride())
                for t in (q, weights, keys, result, positions, valid)
            ]
            raise ValueError(f"{KNOB}: invalid inputs {details}, live={live}")
        width, k = keys.shape[0], result.shape[1]
        rows, positions, valid = (
            last_rows(q.shape[0], width, tile),
            positions.long().contiguous(),
            valid.contiguous(),
        )
        if rows < MIN_ROWS:
            return 0
        stream = torch.cuda.current_stream(q.device).cuda_stream
        stride = -(-width // LINE) * LINE
        everyone = torch.empty(
            CARDS, q.shape[0], ASK_BYTES, dtype=torch.uint8, device=q.device
        )
        mine = everyone[self.rank]
        self._done(
            self._ask(
                mine.data_ptr(),
                q.data_ptr(),
                weights.data_ptr(),
                q.shape[0],
                self.status.data_ptr(),
                stream,
            ),
            "the questions",
        )
        self.comm.all_gather(everyone, mine)
        for first, count, part in groups(rows, stride, self.room):
            # The original row count determines the last reduction tile.
            code = self._score(
                everyone.data_ptr(),
                keys.data_ptr(),
                self.boxes,
                self.room,
                self.rank,
                q.shape[0],
                width,
                live,
                stride,
                first,
                count,
                part,
                tile,
                self.largest_sum,
                self.orders,
                stream,
            )
            self._done(code, f"scores of {count} rows, {width} keys")
            self.comm.all_gather(
                self.four, self.one
            )  # nobody picks before all four have written
            low = (
                first // tile * tile
            )  # today's sums are of whole tiles, and every card takes part in them
            want = (
                today(low, min(-(-(first + count) // tile) * tile, q.shape[0]))
                if self.check
                else None
            )
            own = slice(
                first + self.rank * part,
                min(first + (self.rank + 1) * part, first + count),
            )
            picked = torch.empty(CARDS, part, k, dtype=result.dtype, device=q.device)
            local = picked[self.rank]
            if own.stop > own.start:
                n = own.stop - own.start
                if want is not None:
                    self._compare(n, stride, want[own.start - low : own.stop - low])
                self._topk(
                    local[:n],
                    self._table(n, stride)[:, :width],
                    positions[own],
                    valid[own],
                    ratio,
                )
            self.comm.all_gather(
                picked, local
            )  # and nobody writes the next group before all four have picked
            result[first : first + count] = picked.view(CARDS * part, k)[:count]
        logger.info_once(
            "%s ran: %d/%d rows, %d keys, tile %d",
            KNOB,
            rows,
            tokens,
            width,
            tile,
            scope="process",
            key=KNOB,
        )
        return rows

    def _table(self, rows: int, stride: int) -> Tensor:
        """This card's inbox: the finished scores of the rows it picks for."""
        from vllm.model_executor.layers.quantization.gguf_shared_prefill import (
            _DeviceView,
        )

        return torch.as_tensor(
            _DeviceView(self.boxes[self.rank], (rows, stride * 2), "|u1"),
            device=self.one.device,
        ).view(torch.float16)

    def _compare(self, rows: int, stride: int, want: Tensor) -> None:
        """VLLM_V41_INDEX_PLACE=check: today's sum of the same rows, every word."""
        got = self._table(rows, stride).view(torch.int16)
        wrong = int(
            (got[:, : want.shape[1]] != want.contiguous().view(torch.int16)).sum()
        )
        if wrong:
            raise RuntimeError(
                f"{KNOB}=check: {wrong} of {want.numel()} scores "
                "differ from today's sum"
            )


def know_short_sums(
    rank: int,
    device: torch.device,
    orders: Sequence[int],
    nccl_sum: Callable[[Tensor], Tensor],
) -> None:
    """Check learned NCCL pieces at the lower bound and a real last tile."""
    from .v41_rows_exchange import _ORDERS, _WITNESS

    kinds = torch.tensor(
        [_ORDERS.index((o & 3, o >> 2)) for o in orders], device=device
    )
    for numbers in (SHORT + 3, 29 * 126852):
        channel = (numbers + 49151) // 49152 * 4096
        at = torch.arange(numbers, device=device)
        nth = (at // channel).clamp(max=11)
        count = (numbers - nth * channel).clamp(max=channel)
        count = torch.where(nth == 11, numbers - 11 * channel, count)
        piece = 4 * nth + (at - nth * channel) // ((count + 31) // 32 * 8)
        for cards, results in _WITNESS:
            total = nccl_sum(
                torch.full((numbers,), cards[rank], dtype=torch.float16, device=device)
            )
            wrong = int(
                (
                    total
                    != torch.tensor(results, dtype=torch.float16, device=device)[
                        kinds[piece]
                    ]
                ).sum()
            )
            if wrong:
                raise RuntimeError(
                    f"{KNOB}: NCCL adds {wrong} of {numbers} numbers "
                    "in another order than it was learned in"
                )


def attach(push: IndexPush, check: bool) -> None:
    """One side per rank, after INDEX_LONG has learned the reduction order."""
    if push.long is None:
        raise ValueError(f"{KNOB} needs VLLM_V41_INDEX_LONG for NCCL orders")
    comm, orders = push.long.comm, list(push.long.orders)
    know_short_sums(push.rank, comm.device, orders, comm.all_reduce)
    push.place = IndexPlace(push, comm, orders, check, push.box_bytes() - FLAGS)
    logger.info("%s=%s active (rank %d)", KNOB, "check" if check else "1", push.rank)
