# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_CUTLASS: a prompt step's FP16 multiplies by NVIDIA CUTLASS programs of our choice.

cuBLAS picks its program from the shape. At many row counts that is not the fastest, or it adds in another order and the
rows have to be filled up to a count where it does not (prompt_cache._EXACT). kernels/v41cut/cut.cu holds four CUTLASS
programs which all add in the order of the packed multiply: the same bytes at every count from 65 to 4,096,
tested on a card. So the fastest one may run at each.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from typing import Final, NamedTuple

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels import v41_few_rows as few

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_CUTLASS"
ENABLED: bool = envs.VLLM_V41_CUTLASS
LIBRARY: Final = Path(__file__).parents[2] / "model_executor" / "kernels" / "v41cut.so"
PROGRAMS: Final = "abcd"  # a block makes 64 x 64, 64 x 128, 128 x 128 or 128 x 256 words
STEP: Final = 64  # rows
MOST: Final = 4096

# By [k, n, groups]: a letter for each 64 rows, the program for up to 64, 128, ... 4,096 of them; "." the way without the switch.
# MEASURED 2026-12-28 on a V100 at 185 W: the largest block within 3 % of the fastest program,
# for the larger block costs less energy, and a long read runs at the power limit.
BOOK: dict[tuple[int, int, int], str] = {
    (1280, 8192, 1): "..dd..ddddbddd.cdddddddddcdddddddddddddddddddddddddddddddddddddd",  # wq_b
    (2048, 5120, 1): ".accbdddbcbdddddccddddddccdddddddcdddddddcddddddccddddddccdddddd",  # wo_b
    (4096, 1024, 2): ".aabaaacccdbbbbdddddccdcdcddddddddddddddccccdcddddddddddddddcccc",  # wo_a, both groups in one launch
    (5120, 1152, 1): "....aaaa.aaaa..b.dddddddddd..dd.ccccbcbcdddddddddddddddddddd.dd.",  # the shared expert's gate and up
    (5120, 1792, 1): ".aaaa.aa..bddddddddd....bcdddddddddddddddd....dcdddddddd.dd.....",  # wq_a and wkv
    (6144, 6400, 1): ".cbd.dddddddddddddccddddccdddddddddddddddddddddddddddddddddddddd",  # the Engram's projections
}


class _Call(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("x", "w", "out")] + [
        (name, ct.c_int64) for name in ("ldx", "ldw", "ldo", "m", "n", "k", "groups")
    ]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.cut_launch.argtypes = [ct.POINTER(_Call), ct.c_int, ct.c_void_p]
    return lib


@cache
def _library() -> ct.CDLL:
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError(f"{KNOB} requires sm_70")
    if hashlib.sha256(LIBRARY.read_bytes()).hexdigest() != LIBRARY.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"{KNOB} library digest mismatch at {LIBRARY}")
    logger.info("%s=1 active", KNOB)
    return load(LIBRARY)


class Few(NamedTuple):
    """FEW and CUTLASS use overlapping program numbers."""

    number: int


_SPLIT_QKV = ContextVar("v41_split_qkv", default=False)


def split_qkv(
    local: Tensor, query: torch.nn.Module, window: torch.nn.Module
) -> tuple[Tensor, Tensor] | None:
    """A 900-row turn supplies just 225 rows here. Keep its usual product.

    The existing packer makes two program choices, before and after padding.
    Keep both inside this synchronous call. No state survives a slice or error.
    """
    from . import prompt_cache as pc

    if not few.ON or len(local) > few.MOST:
        return pc.qkv(local, query, window)
    token = _SPLIT_QKV.set(True)
    try:
        return pc.qkv(local, query, window)
    finally:
        _SPLIT_QKV.reset(token)


def program(rows: int, k: int, n: int, groups: int = 1) -> int | Few | None:
    """The program for ``rows`` rows times [k, n], or None: the way without the switch."""
    if (
        few.ON and not _SPLIT_QKV.get()
        and (number := few.form(rows, k, n, groups)) is not None
    ):
        return Few(number)
    book = BOOK.get((k, n, groups)) if ENABLED and STEP < rows <= MOST else None
    letter = "." if book is None else book[(rows - 1) // STEP]
    return None if letter == "." else PROGRAMS.index(letter)


def launch(
    x: Tensor, w: Tensor, out: Tensor, program: int | Few, groups: int = 1
) -> None:
    """``out`` [m, groups n] = ``x`` [m, groups k] times ``w`` [k, groups n], each group by itself, on the current stream."""
    if isinstance(program, Few):
        few.multiply(x, w, out, program.number, groups)
        return
    (m, wide), (k, across) = x.shape, w.shape
    if (
        wide != groups * k
        or across % groups
        or out.shape != (m, across)
        or any(t.dtype != torch.float16 or t.device != x.device or t.stride(1) != 1 or t.data_ptr() % 16 or t.stride(0) % 8 for t in (x, w, out))
    ):
        raise ValueError(f"{KNOB} cannot multiply {tuple(x.shape)} by {tuple(w.shape)} into {tuple(out.shape)}")
    call = _Call(x.data_ptr(), w.data_ptr(), out.data_ptr(), x.stride(0), w.stride(0), out.stride(0), m, across // groups, k, groups)
    if code := _library().cut_launch(ct.byref(call), program, torch.cuda.current_stream(x.device).cuda_stream):
        raise RuntimeError(f"{KNOB}: the launch failed with {code}")


def multiply(x: Tensor, w: Tensor, out: Tensor, groups: int = 1) -> bool:
    """``launch`` with the book's program, or False where the way without the switch runs."""
    chosen = program(x.shape[0], w.shape[0], w.shape[1] // groups, groups)
    if chosen is not None:
        launch(x, w, out, chosen, groups)
    return chosen is not None


def short_shared(
    x: Tensor, gate: torch.nn.Module, up: torch.nn.Module
) -> tuple[Tensor, Tensor] | None:
    """The shared expert's separate stream below the cuBLAS threshold.

    Use the loan's ready event or this stream's unpack buffer. No cuBLAS
    handle or workspace on the second stream. Larger calls enter via
    prompt_cache.shared_pair and use the same program table.
    """
    from . import prompt_cache as pc

    if not pc.JOINED_BLAS or len(x) >= pc._JOINED_ROWS:
        return None
    k, n = pc._SHARED_K, pc._SHARED_N
    number = few.form(len(x), k, 2 * n)
    if number is None or torch.cuda.is_current_stream_capturing():
        return None
    loan = pc._loan
    if loan is not None and pc.Half.JOINED in loan.kinds:
        weight = loan.joined(gate, up)
    else:
        weight = pc.scratch(x.device, k, 2 * n)
        pc._unpack_joined(pc._shared_parts(gate, up), weight)
    both = x.new_empty((len(x), 2 * n))
    few.multiply(x.contiguous(), weight, both, number)
    return both[:, :n].contiguous(), both[:, n:].contiguous()
