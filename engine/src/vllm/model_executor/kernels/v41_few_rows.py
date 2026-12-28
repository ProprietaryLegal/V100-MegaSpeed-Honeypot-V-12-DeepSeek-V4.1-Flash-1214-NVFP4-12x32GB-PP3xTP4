# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_FEW_ROWS uses smaller dense tiles for short prompts.

cuBLAS cuts a product into tiles of 128 x 128 outputs. A turn has 65 to about
1,000 rows and a card multiplies a quarter of them by wq_a and wkv: two tiles
by fourteen for the card's 80 units, so most of it stands still. kernels/v41few
makes tiles of 64 x 64, 64 x 96 or 128 x 64 outputs with the same chain of
additions as the cuBLAS programs of fixed_blas.EXACT, so with the bytes of the
packed multiply in an earlier test (65 to 1,100).

FORMS keeps the short products of the table of an earlier build of ours. Longer calls keep
the serving choice, including CUTLASS, on this twelve-card engine.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_FEW_ROWS"
ON: bool = envs.VLLM_V41_FEW_ROWS
LIBRARY: Final = Path(__file__).with_name("v41few.so")
LEAST: Final = 65  # a product of fewer rows was never compared
# MEASURED on 1214, layers 8, 20 and 36, 5 paired laps of 32 layer calls each. All 45
# laps at 128, 220 and 256 were shorter, though four sets missed the spread
# test. All six medians at 320 and 384 were slower.
MOST: Final = 256
STAGE: Final = 64
BLOCK: Final = ((64, 64), (64, 96), (128, 64))  # rows and columns of a block, by form

# (k, columns, groups) maps to inclusive last counts and program numbers.
# Measured for an earlier build of ours on one V100 at 1,053 MHz, the unpacking cost included.
FORMS: Final[dict[tuple[int, int, int], tuple[tuple[int, int], ...]]] = {
    (5120, 1792, 1): ((128, 0), (MOST, 1)),  # wq_a and wkv
    (5120, 1152, 1): ((MOST, 0),),  # the shared expert's gate and up
    (4096, 1024, 2): (
        (128, 0),
        (192, 1),
        (MOST, 2),
    ),  # wo_a, both groups in one launch
    (1280, 8192, 1): ((128, 2),),  # wq_b
}


class _Args(ct.Structure):
    _fields_ = [
        ("x", ct.c_void_p), ("w", ct.c_void_p), ("out", ct.c_void_p),
        ("ldx", ct.c_int64), ("ldw", ct.c_int64), ("ldo", ct.c_int64),
        ("rows", ct.c_int), ("k", ct.c_int), ("n", ct.c_int), ("groups", ct.c_int),
    ]  # fmt: skip


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.few_multiply.argtypes = [ct.POINTER(_Args), ct.c_int, ct.c_void_p]
    return lib


@cache
def _library() -> ct.CDLL:
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError(f"{KNOB} requires sm_70")
    if (
        hashlib.sha256(LIBRARY.read_bytes()).hexdigest()
        != LIBRARY.with_suffix(".sha256").read_text().split()[0]
    ):
        raise RuntimeError(f"{KNOB} library digest mismatch at {LIBRARY}")
    return load(LIBRARY)


def form(rows: int, k: int, n: int, groups: int = 1) -> int | None:
    """The form for ``groups`` products of ``rows`` rows, or None: today's way."""
    if not ON or not LEAST <= rows <= MOST:
        return None
    for last, number in FORMS.get((k, n, groups), ()):
        if rows <= last:
            return number
    return None


def arguments(x: Tensor, w: Tensor, out: Tensor, groups: int) -> _Args:
    """Each group multiplies its k input columns by its n weight columns."""
    if groups not in (1, 2) or x.ndim != 2 or w.ndim != 2:
        raise ValueError(
            f"{KNOB} cannot multiply {tuple(x.shape)} by {tuple(w.shape)} "
            f"as {groups} products"
        )
    (rows, wide), (k, columns) = x.shape, w.shape
    n = columns // groups
    if not (
        x.dtype == w.dtype == out.dtype == torch.float16
        and x.device == w.device == out.device
        and wide == groups * k
        and columns == groups * n
        and out.shape == (rows, columns)
        and rows > 0
        and k > 0
        and k % STAGE == 0
        and 0 < n < 2**31
        and n % 8 == 0
        and all(
            t.stride(1) == 1 and t.stride(0) >= t.shape[1] and t.stride(0) % 8 == 0
            for t in (x, w, out)
        )
        and all(t.data_ptr() % 16 == 0 for t in (x, w, out))
        and (rows - 1) * x.stride(0) + wide < 2**31
        and STAGE * w.stride(0) < 2**31
    ):
        raise ValueError(
            f"{KNOB} cannot multiply {tuple(x.shape)} {x.dtype} "
            f"by {tuple(w.shape)} {w.dtype} into {tuple(out.shape)} "
            f"as {groups} products"
        )
    return _Args(
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        x.stride(0),
        w.stride(0),
        out.stride(0),
        rows,
        k,
        n,
        groups,
    )


def multiply(x: Tensor, w: Tensor, out: Tensor, number: int, groups: int = 1) -> None:
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError(f"{KNOB} needs the active CUDA device, got {x.device}")
    code = _library().few_multiply(
        ct.byref(arguments(x, w, out, groups)),
        number,
        torch.cuda.current_stream(out.device).cuda_stream,
    )
    if code:
        raise RuntimeError(f"{KNOB}: the launch failed with {code}")
    logger.info_once(
        "%s ran: %d rows, %d x %d, %d groups, form %d",
        KNOB,
        len(x),
        len(w),
        w.shape[1] // groups,
        groups,
        number,
        scope="process",
        key=KNOB,
    )
