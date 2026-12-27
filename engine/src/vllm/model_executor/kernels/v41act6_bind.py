# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ACT6: the routed experts' second multiply of a six-row round with the limited SwiGLU before it, in one launch (v41act6.so).

It stands for v41tiles' swiglu and v41slimx's w2: the same bytes. Every block activates the rows of its own expert in shared memory,
from what the first multiply has written.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41evict

logger = init_logger(__name__)
ROUTES, EXPERTS, DEEP, WIDE = 36, 384, 576, 5120


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.act6.argtypes, lib.act6.restype = [ct.POINTER(ct.c_void_p), ct.c_void_p], ct.c_int
    return lib


@cache
def library() -> ct.CDLL:
    path = v41evict.build_of(Path(__file__).with_name("v41act6.so"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41act6 digest mismatch at {path}")
    return load(path)


@cache
def _witness() -> None:
    logger.info("VLLM_V41_ACT6=1 captured on SM70: the experts' second multiply activates its own rows")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def down6(
    up: Tensor, codes: Tensor, scales: Tensor, global_scales: Tensor, perm: Tensor, ids: Tensor, off: Tensor, out: Tensor,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream,
) -> None:  # fmt: skip
    """`up`: the first multiply's 36 rows, 576 gates and the 576 numbers they pass on. `perm`, `ids`, `off`: the plan of both multiplies."""
    lib, on = lib or library(), up.device
    f16, u8, i32 = torch.float16, torch.uint8, torch.int32
    wanted = (
        (codes, (EXPERTS, WIDE, DEEP // 2), u8, 8), (scales, (EXPERTS, WIDE, DEEP // 32), u8, 1), (global_scales, (EXPERTS,), torch.float32, 4),
        (up, (ROUTES, 2 * DEEP), f16, 2), (perm, (ROUTES,), i32, 4), (ids, (ROUTES,), i32, 4), (off, (ROUTES + 1,), i32, 4), (out, (ROUTES, WIDE), f16, 4),
    )  # fmt: skip
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41act6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    if code := lib.act6((ct.c_void_p * len(wanted))(*(t.data_ptr() for t, *_ in wanted)), stream()):
        raise RuntimeError(f"v41act6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness()
