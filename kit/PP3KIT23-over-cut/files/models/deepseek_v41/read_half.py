# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_HALF shares one long read between X and P.

X owns layers 0–13, Y owns 14–27 and P owns 28–39. Far enough from the end
of the prompt, Y stops after storing source 20 and P only mirrors that source.
X then sets the pace. P can make the attention sums for layers 1–13 without
the experts or the residual. Each X rank sends its quarter of the normalized
queries and window rows to its partner through host memory.

One chunk alone would wait for each answer. X carries up to three chunks at
different layers. In steady state during step k,

* X finishes chunk k-2, continues k-1 and starts k.
* Y runs k-3.
* P answers X first, then runs its ordinary share of k-4.

Piece i runs layer i from its answer and layer i+1 up to its question. The
last piece hands the chunk to Y. Each layer sees the chunks in position order.
P uses X's sum order. X keeps the authoritative keys, rows, windows, partial
pairs and Engram history. P keeps the matrices and a copy of sources 2 and 8
only for the current run.

v41_read_slices.Lanes determines which chunks move. This module describes the
order and messages. read_half_run implements both sides.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeVar

from vllm import envs

if TYPE_CHECKING:
    import torch

    from .model import V41Attention, _OwnRows
    from .parts import Parts

_T = TypeVar("_T")

KNOB: Final = "VLLM_V41_READ_HALF"
ON: Final[bool] = envs.VLLM_V41_READ_HALF

CHUNK: Final = 4092
BOARD: Final = 4
SHARE: Final = CHUNK // BOARD  # rows a card, the same for all four
RATIO: Final = 2
PAIRS: Final = CHUNK // RATIO  # rows and keys a chunk adds to a source
STAGES: Final = (14, 14, 12)
PIECES: Final = STAGES[0]
SERVED: Final = range(1, STAGES[0])
SOURCES: Final = (2, 8)

HIDDEN: Final = 5120
QUERY: Final = 1280
WINDOW: Final = 512
WINDOW_ROWS: Final = 256
INDEX_HEADS: Final = 8  # a card's quarter
ROW_BYTES: Final = 288  # kv_pack.C_ROW, which only a worker can import
KEY_BYTES: Final = 68  # kv_pack.I_ROW
HALF_BYTES: Final = 2
ANSWER_BYTES: Final = SHARE * HIDDEN * HALF_BYTES


class Fault(RuntimeError):
    """The two boards do not stand where this plan has them."""


# ---- which chunks, and in which order

THIRDS: Final = 3
# In every turn the chunk in its middle third goes first, then the oldest, then the
# newest: simulated with the
# boards' measured times this order leaves the first board the fewest waits (297 ms a
# step, the worst order 376).
ORDER: Final = (1, 2, 0)


def takes(start: int, rows: int) -> bool:
    """Whether a chunk may be read that way. Never a text's first one: the experts are
    open to its first row
    (VLLM_V41_NON_BOS_GUARD). Pairs and quarters begin with it. Over a power of two of
    keys NCCL itself would add a
    block's scores, in an order that is the board's own; every other sum of a selection
    has an order both can take."""
    keys = (start + rows) // RATIO
    return rows == CHUNK and start > 0 and start % 4 == 0 and keys & (keys - 1) != 0


LEAST: Final = 5  # whole chunks; the next function says of what


def pays(rows: int) -> bool:
    """Whether sharing may begin with ``rows`` of a prompt still to come. In the first
    two steps of a run and in its last two the first board holds one or two thirds and
    waits for its answers, however long the run is, and a short read is longer for it.
    On the server a prompt's first chunk is never shared: with 4 whole chunks behind it
    a read took 1.0 % longer, with 5 it took 3.9 % less, with 9 it took 9.3 % less."""
    return rows // CHUNK >= LEAST


def pieces(third: int) -> range:
    """The pieces of a chunk's ``third`` step on the first board."""
    if not 0 <= third < THIRDS:
        raise Fault(f"{KNOB}: third {third} of {THIRDS}")
    return range(third * PIECES // THIRDS, (third + 1) * PIECES // THIRDS)


def turns(thirds: Sequence[int]) -> Iterator[tuple[int, int]]:
    """The first board's step, chunks oldest first and the third each of them is in:
    which of them runs which piece,
    in the order of the launches on both boards."""
    if not thirds or sorted(set(thirds), reverse=True) != list(thirds):
        raise Fault(f"{KNOB}: chunks in thirds {list(thirds)}, oldest first")
    for turn in range(max(len(pieces(t)) for t in thirds)):
        for third in ORDER:
            if third in thirds and turn < len(pieces(third)):
                yield thirds.index(third), pieces(third)[turn]


@dataclass(frozen=True)
class Step:
    """The first board's step: its chunks by their first rows, the oldest first, and the
    third each of them is in.
    ``opens``: a run of such chunks begins with it, the last board has nothing yet of
    what was before."""

    starts: tuple[int, ...]
    thirds: tuple[int, ...]
    opens: bool

    def __post_init__(self) -> None:
        one_behind_the_other = all(
            b - a == CHUNK for a, b in zip(self.starts, self.starts[1:])
        )
        if (
            not self.starts
            or len(self.starts) != len(self.thirds)
            or not one_behind_the_other
            or not all(takes(start, CHUNK) for start in self.starts)
            or tuple(sorted(set(self.thirds), reverse=True)) != self.thirds
            or not 0 <= self.thirds[-1] <= self.thirds[0] < THIRDS
            or self.opens
            and self.thirds != (0,)
        ):
            raise Fault(f"{KNOB}: not a step: {self}")

    def turns(self) -> list[tuple[int, int]]:
        """Which chunk, by its first row, runs which piece, in the order of the
        launches."""
        return [(self.starts[place], piece) for place, piece in turns(self.thirds)]


def asked(piece: int) -> int | None:
    """The layer whose question ends a piece; None: the chunk leaves the board with
    it."""
    return piece + 1 if piece + 1 < PIECES else None


def sums(piece: int) -> int:
    """The sums over the four cards of the first board in a piece: the words' embeddings
    and layer 0 whole, of the others the experts'. Of each a card reads its own rows."""
    return 1 if piece else 3


def source(layer: int) -> int | None:
    """The source whose rows and keys a layer attends to."""
    return max((s for s in SOURCES if s <= layer), default=None)


# ---- what goes over, in this order on both boards


@dataclass(frozen=True)
class Windows:
    """The last 256 window rows of every served layer, as the first of a run of such
    chunks begins."""


@dataclass(frozen=True)
class Before:
    """Some of the rows of a source that were there before that chunk, and their
    keys."""

    source: int
    pairs: range


@dataclass(frozen=True)
class Query:
    """Queries and window rows, ready before compression at a source."""


@dataclass(frozen=True)
class SourceRows:
    """Weights, new keys and values for the preceding query at layer 2 or 8."""


Message = Windows | Before | Query | SourceRows

_BEFORE_PAIRS: Final = (
    4 * PAIRS
)  # of one message, so that the landing buffer is not larger for it than for a question


def opening(start: int) -> Iterator[Windows | Before]:
    """What goes over before the first question of a run that begins at row
    ``start``."""
    yield Windows()
    for s in SOURCES:
        for first in range(0, start // RATIO, _BEFORE_PAIRS):
            yield Before(s, range(first, min(first + _BEFORE_PAIRS, start // RATIO)))


def pairs(start: int) -> range:
    """The rows of a source's tables that the chunk from row ``start`` on fills."""
    return range(start // RATIO, start // RATIO + PAIRS)


def sizes(message: Message) -> list[int]:
    """The byte counts of a message's fields."""
    match message:
        case Windows():
            return [WINDOW_ROWS * WINDOW * HALF_BYTES] * len(SERVED)
        case Before(pairs=some):
            return [len(some) * KEY_BYTES, len(some) * ROW_BYTES]
        case Query():
            return [SHARE * QUERY * HALF_BYTES, SHARE * WINDOW * HALF_BYTES]
        case SourceRows():
            return [
                CHUNK * INDEX_HEADS * HALF_BYTES,
                PAIRS * KEY_BYTES,
                PAIRS * ROW_BYTES,
            ]


def largest() -> list[int]:
    """The fields of the message that needs the most room."""
    return max(
        (
            sizes(m)
            for m in (
                Windows(),
                Before(SOURCES[0], range(_BEFORE_PAIRS)),
                Query(),
                SourceRows(),
            )
        ),
        key=sum,
    )


# ---- an attention that another board makes


class Sum(ABC):
    """A half's sum over the four cards, of which this card has its own rows and no
    others."""

    @abstractmethod
    def __getitem__(self, part: slice) -> torch.Tensor: ...


class Promised(ABC):
    """What a served layer's attention returns on the first board. Other chunks run
    until ``take``."""

    @abstractmethod
    def take(self) -> Sum: ...


class Far(ABC):
    """The attentions of one chunk, made on the other board. The model asks it in this
    order."""

    @abstractmethod
    def begin(self) -> None:
        """The chunk's token history is hashed and its Engram rows are on their way: the
        chat's next chunk may be hashed."""

    @abstractmethod
    def serves(self, layer: int) -> bool: ...

    @abstractmethod
    def ask(
        self,
        attention: V41Attention,
        x: torch.Tensor | _OwnRows,
        positions: torch.Tensor,
        table: torch.Tensor,
    ) -> Promised:
        """In place of a served layer's attention on its input ``x``."""

    @abstractmethod
    def close(self) -> None:
        """Behind the chunk's last layer on this board: the windows of the served layers
        stand as after any chunk."""


# ---- the two sides, as v41_read_lane.ReadLane drives them


class First(ABC):
    """The first board's side, one a worker."""

    @abstractmethod
    def step(self, step: Step) -> AbstractContextManager[None]:
        """Around the pieces of a step."""

    @abstractmethod
    def parts(self, start: int, opens: bool, forward: Parts[_T]) -> Parts[_T]:
        """A chunk's forward from row ``start`` on, whose attentions the last board
        makes."""

    @abstractmethod
    def close(self) -> None:
        """The server stops: every message has left this card."""


class Last(ABC):
    """The last board's side, one a worker."""

    @abstractmethod
    def help(self, step: Step) -> None:
        """Makes the attentions of that step."""

    @abstractmethod
    def close(self) -> None:
        """The server stops: every message has left this card."""
