# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two prompt projections and SwiGLU of one resident 1214 expert bank."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import (
        NativeExpertSet,
    )

logger = init_logger(__name__)
_LIBRARY = Path(__file__).with_name("v41_native_prompt.so")


def supports(rows: int) -> bool:
    """Leave short tails, decode and larger batches on their existing paths."""
    return 64 <= rows <= 4092


class _Bank(ct.Structure):
    _fields_ = [
        ("codes", ct.c_void_p * 2),
        ("scales", ct.c_void_p * 2),
        ("globals", ct.c_void_p * 2),
        ("slot", ct.c_void_p),
        ("count", ct.c_int),
    ]


@cache
def library(path: Path = _LIBRARY) -> ct.CDLL:
    expected = path.with_suffix(".sha256").read_text().strip()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"VLLM_V41_NATIVE_PROMPT digest mismatch at {path}")
    lib = ct.CDLL(str(path))
    lib.v41_native_prompt_side.argtypes = [ct.c_int]
    lib.v41_native_prompt_side.restype = ct.c_size_t
    p = ct.c_void_p
    lib.v41_native_prompt_rows.argtypes = [p, ct.POINTER(_Bank), p, p, p, p, ct.c_int]
    lib.v41_native_prompt_rows.restype = ct.c_int
    return lib


@cache
def _witness() -> None:
    logger.info("VLLM_V41_NATIVE_PROMPT ran: packed576, six routes on SM70")


def _need(
    name: str,
    tensor: Tensor,
    dev: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    alignment: int,
) -> int:
    if (
        tensor.device != dev
        or tensor.dtype != dtype
        or tensor.shape != shape
        or not tensor.is_contiguous()
        or tensor.data_ptr() % alignment
    ):
        raise ValueError(
            f"VLLM_V41_NATIVE_PROMPT needs contiguous {name} {shape} {dtype} "
            f"on {dev}, aligned to {alignment} bytes. Got {tensor.shape} "
            f"{tensor.dtype} on {tensor.device}, strides {tensor.stride()}"
        )
    return int(tensor.data_ptr())


class NativePrompt:
    """Borrow one immutable bank. Scratch and outputs belong to the calling stream."""

    def __init__(self, experts: NativeExpertSet, slots: Tensor) -> None:
        from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import (
            NUM_EXPERTS,
            Layout,
        )

        e = experts
        dev = e.q13.device
        if (
            e.layout is not Layout.PACKED
            or e.num_slots != NUM_EXPERTS
            or e.host_backing
            or dev.type != "cuda"
            or torch.cuda.get_device_capability(dev) != (7, 0)
        ):
            raise ValueError(
                "VLLM_V41_NATIVE_PROMPT needs all 384 packed576 experts on SM70"
            )
        n = NUM_EXPERTS
        slot = _need("slots", slots, dev, (n,), torch.int32, 4)
        if not torch.equal(slots.sort().values, torch.arange(n, device=dev)):
            raise ValueError("VLLM_V41_NATIVE_PROMPT needs a permutation of 384 slots")
        q13, s13, q2, s2 = e._shapes(n, e.layout)
        self._bank = _Bank(
            (
                _need("q13", e.q13, dev, q13, torch.uint8, 8),
                _need("q2", e.q2, dev, q2, torch.uint8, 8),
            ),
            (
                _need("s13", e.s13, dev, s13, torch.uint8, 1),
                _need("s2", e.s2, dev, s2, torch.uint8, 1),
            ),
            (
                _need("g1", e.g1, dev, (n,), torch.float32, 4),
                _need("g2", e.g2, dev, (n,), torch.float32, 4),
            ),
            slot,
            n,
        )
        # Keep the owners of all seven pointers alive, including across layer calls.
        self._experts, self._slots = e, slots
        self._lib = library()

    def __call__(self, x: Tensor, ids: Tensor) -> Tensor:
        n, dev = len(x), self._slots.device
        if not supports(n):
            raise ValueError(f"VLLM_V41_NATIVE_PROMPT unsupported size {n}")
        source = _need("x", x, dev, (n, 5120), torch.float16, 16)
        routes = _need("ids", ids, dev, (n, 6), torch.int32, 4)
        with torch.cuda.device(dev):
            side = torch.empty(
                self._lib.v41_native_prompt_side(n), dtype=torch.uint8, device=dev
            )
            y = x.new_empty((6 * n, 5120))
            rc = self._lib.v41_native_prompt_rows(
                torch.cuda.current_stream().cuda_stream,
                ct.byref(self._bank),
                source,
                routes,
                side.data_ptr(),
                y.data_ptr(),
                n,
            )
            if rc:
                raise RuntimeError(f"VLLM_V41_NATIVE_PROMPT CUDA {rc} at {n} rows")
        _witness()
        return y
