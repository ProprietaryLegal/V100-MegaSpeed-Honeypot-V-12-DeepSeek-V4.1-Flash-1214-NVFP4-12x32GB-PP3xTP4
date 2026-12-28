# SPDX-License-Identifier: Apache-2.0
"""The drafter's own kernels (v41draft5.so, kernels/v41draft5): their arguments, field by field as in the sources, and how the library is opened."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Iterable
from functools import cache
from pathlib import Path

CARDS, ROWS, ROUTES, HIDDEN, INNER, KEY, HEADS = 4, 5, 15, 5120, 576, 512, 16
LAYERS, TAPS, CHECKED = 3, 3, 6  # of the keys a round leaves; CHECKED: its positions
RANK, DIRECTIONS, WORDS, LANES = 256, 768, 512, 32  # of the guesses; WORDS: of the vocabulary, a block's
_P, _I, _F, _L = ct.c_void_p, ct.c_int32, ct.c_float, ct.c_int64


def _pointers(*names: str) -> list[tuple[str, type]]:
    return [(name, _P) for name in names]


class Dense(ct.Structure):
    _fields_ = _pointers("codes", "scale")


class Weights(ct.Structure):
    _fields_ = _pointers("pre", "post", "comb")


class Attend(ct.Structure):
    _fields_ = [
        ("wq_a", Dense), ("wkv", Dense), ("wq_b", Dense), ("wo_a", Dense * 2), ("wo_b", Dense),
        *_pointers("x", "q_norm", "k_norm", "positions", "slots", "rope", "cache", "table", "sink", "qa", "kv", "keys", "q", "seen", "low", "out", "turn", "scores", "arrived"),
        ("stride", _L), ("length", _L), ("block", _I),
    ]  # fmt: skip


class Settle(ct.Structure):
    _fields_ = [
        ("box", _P * CARDS),
        *_pointers("x", "shared", "before", "residual", "post", "comb", "pre", "fn", "scale", "base", "norm", "hidden", "out", "pre_next", "post_next", "comb_next", "sums", "arrived"),
        ("rank", _I),
    ]  # fmt: skip


class Open(ct.Structure):
    _fields_ = [("shared", Dense * 2), *_pointers("x", "both", "gate", "bias", "logits", "probs", "perm", "groups", "off", "count")]


class Down(ct.Structure):
    _fields_ = [*_pointers("both", "weight", "perm", "ids", "off", "code", "scale", "factor"), ("shared", Dense), *_pointers("out")]


class Look(ct.Structure):
    _fields_ = _pointers("hidden", "norm", "down", "unit", "shift_of", "trust_of", "x", "y", "shift", "trust")


class Guess(ct.Structure):
    _fields_ = [
        ("box", _P * CARDS), *((name, _I) for name in ("rank", "start", "count", "vocab", "dead", "pitch")), ("scale", _F),
        *_pointers(
            "y", "shift", "x", "table", "size", "head", "high", "step", "code", "row", "embed", "token", "anchor", "key", "positions", "temperature", "bank",
            "trust", "trust_embed", "row_cost", "turn", "tokens", "score", "drawn",
        ),
    ]  # fmt: skip


class Start(ct.Structure):
    _fields_ = [
        *_pointers("tokens", "kept"), ("table", _P * CARDS), *_pointers("fn", "scale", "base", "norm", "sums", "arrived", "x", "residual"), ("to", Weights),
        *_pointers("anchor", "key", "temperature", "bank"), ("key_is", _L), ("temperature_is", _F), ("bank_is", _I), ("vocab", _I), ("per_card", _I),
    ]  # fmt: skip


class Keys(ct.Structure):
    _fields_ = [
        ("box", _P * CARDS), ("tap", _P * TAPS), *_pointers("matrix"), ("norm", _P * LAYERS), *_pointers("rope"), ("cache", _P * LAYERS),
        *_pointers("sums", "arrived"), ("stride", _L), ("length", _L), ("rank", _I),
    ]  # fmt: skip


class Books(ct.Structure):
    _fields_ = [
        *_pointers("positions", "table", "rejected", "last", "total", "all", "bins", "computed", "at", "predicted", "map"),
        *((name, _I) for name in ("pages", "block", "most", "rows")),
    ]  # fmt: skip


class Round(ct.Structure):
    _fields_ = [("start", Start), ("keys", Keys), ("books", Books)]


# Bytes of the boxes the other cards write into: epoch words and packets of settle.cu, guess.cu, round.cu.
SETTLE_BOX = 80 * 4 + 2 * CARDS * ROWS * HIDDEN * 4
GUESS_BOX = ROWS * CARDS * 64 * 16
KEY_BOX = 16 + 2 * LAYERS * CARDS * CHECKED * (KEY // CARDS) * 4
# By source file: its launches with their arguments, and what its size function must answer.
_LAUNCHES: dict[str, tuple[dict[str, list[type]], list[int]]] = {
    "attend": ({"attend": [ct.POINTER(Attend), _P]}, [ct.sizeof(Attend)]),
    "settle": ({"settle": [ct.POINTER(Settle), _P]}, [SETTLE_BOX, ct.sizeof(Settle)]),
    "open": ({"open": [ct.POINTER(Open), _P]}, [ct.sizeof(Open)]),
    "down": ({"down": [ct.POINTER(Down), _P]}, [ct.sizeof(Down)]),
    "guess": ({"guess_open": [_P], "look": [ct.POINTER(Look), _P], "guess": [ct.POINTER(Guess), _P]}, [GUESS_BOX, ct.sizeof(Look), ct.sizeof(Guess)]),
    "round": ({"round_open": [_P], "share": [_P, _P], "round": [ct.POINTER(Round), ct.c_int, _P]}, [KEY_BOX, ct.sizeof(Round)]),
}  # fmt: skip


def load(path: Path, sources: Iterable[str] = tuple(_LAUNCHES)) -> ct.CDLL:
    """``sources``: the files the library was made of; a test's changed copy is one alone."""
    lib = ct.CDLL(str(path))
    for source in sources:
        launches, wanted = _LAUNCHES[source]
        for name, arguments in launches.items():
            getattr(lib, f"draft5_{name}").argtypes = arguments
        size = getattr(lib, f"draft5_{source}_size")
        size.restype, size.argtypes = ct.c_longlong, [ct.c_int]
        sizes = [size(i) for i in range(len(wanted))]
        if sizes != wanted:
            raise RuntimeError(f"v41draft5: the sizes {sizes} in {path}'s {source} are not this file's {wanted}")
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41draft5.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41draft5 digest mismatch at {path}")
    lib = load(path)
    if lib.draft5_cards() != CARDS:
        raise RuntimeError(f"{path} is a build for tests on one card")
    return lib
