# SPDX-License-Identifier: Apache-2.0
"""Send P's six attention inputs ahead of the residual on the second PP3 link.

The first part includes the mirrored rows. Only the transfer of the local
residual quarter runs beside attention. Join before gathering from neighbours
so that no two TP exchanges can wait for each other. Use the runner's existing
buffers and the ordinary HC kernels, including their rounding and norm.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import torch
import torch.distributed as dist

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.deepseek_v41 import collapse_hc, hc_mixes
from vllm.models.deepseek_v41 import multi_rows
from vllm.models.deepseek_v41.round_beside import Beside, Coming
from vllm.v1.worker.gpu.v41_hop import (
    _CLOCK_HZ,
    ROWS,
    SLOTS,
    WAIT_SECONDS,
    HopTensors,
    _Turns,
    open_send_rail,
    open_take_rail,
    pair,
)

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.contract import StagePlan
    from vllm.models.deepseek_v41.model import DeepseekV41Model, V41Block
    from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)
Mix = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

SWITCH: Final = "VLLM_V41_PP_INPUT_FIRST"
_LIBRARY: Final = Path(__file__).parents[3] / "model_executor/kernels/v41enter.so"
CARDS: Final = 4


class _Take(ct.Structure):
    _fields_ = [
        ("rank", ct.c_int),
        ("turn", ct.c_void_p),
        ("landing", ct.c_void_p),
        ("relays", ct.c_void_p * CARDS),
        ("input", ct.c_void_p),
        ("pre", ct.c_void_p),
        ("rows", ct.c_void_p),
        ("keys", ct.c_void_p),
        ("hidden", ct.c_void_p),
        ("taken", ct.c_void_p),
        ("status", ct.c_void_p),
        ("limit", ct.c_int64),
    ]


class Library:
    _one: Library | None = None

    def __init__(self, path: Path) -> None:
        expected = path.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{SWITCH} library digest mismatch at {path}")
        self.lib = lib = ct.CDLL(str(path))
        p, i, take = ct.c_void_p, ct.c_int, ct.POINTER(_Take)
        lib.v41enter_landing_bytes.restype = ct.c_int64
        lib.v41enter_relay_bytes.restype = ct.c_int64
        lib.v41enter_send.argtypes = [i, p, p, p, p, p, p, ct.c_uint32, p]
        lib.v41enter_post.argtypes = lib.v41enter_finish.argtypes = [take, i, p]
        self.landing: int = lib.v41enter_landing_bytes()
        self.relay: int = lib.v41enter_relay_bytes()
        if SLOTS != 8 or (self.landing, self.relay) != (143616, 430720):
            raise RuntimeError(f"{SWITCH} incompatible landing or relay sizes")

    @classmethod
    def get(cls) -> Library:
        if cls._one is None:
            if torch.cuda.get_device_capability() != (7, 0):
                raise RuntimeError(f"{SWITCH} requires sm_70")
            cls._one = cls(_LIBRARY)
        return cls._one


@dataclass(frozen=True)
class FirstLayer:
    norm: torch.Tensor
    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor


@dataclass(frozen=True)
class Entry:
    layer: FirstLayer
    at: HopTensors


class Rail(Enum):
    HOP = auto()
    SEND = auto()
    RECEIVE = auto()


def rail(plan: StagePlan) -> Rail:
    """Y→P saved at least 56 µs. X→Y was inside the old spread, so keep HOP6."""
    if (
        plan.stages != 3
        or not 0 <= plan.rank < 3
        or plan.first != (0, 14, 28)[plan.rank]
    ):
        raise ValueError(f"{SWITCH} needs PP3 starting at 0, 14, 28")
    if plan.sends_engram is not None or (plan.is_first and plan.tail_engram != 14):
        raise ValueError(f"{SWITCH} needs Engram 14 on X")
    if plan.is_first:
        return Rail.HOP
    if (plan.mirror_source if plan.is_last else plan.export_source) != 20:
        raise ValueError(f"{SWITCH} needs the layer 20 mirror from Y to P")
    return Rail.RECEIVE if plan.is_last else Rail.SEND


def stage_entry(
    model: DeepseekV41Model, buffers: IntermediateTensors | None
) -> Entry | None:
    """Only P supplies its norm and runner storage for input-first."""
    plan, first = model.stage, model.start_layer
    if first != plan.first:
        raise ValueError(f"{SWITCH} layer {first} disagrees with stage {plan}")
    role = rail(plan)
    if envs.VLLM_V41_HC_FUSED != "1" or multi_rows.ENABLED or envs.VLLM_V41_TWICE:
        raise ValueError(f"{SWITCH} needs fused layers, one chat and TWICE off")
    if role is not Rail.RECEIVE:
        return None
    layer = cast("V41Block", model.layers[first])
    if model.start_side is not None:
        raise ValueError(f"{SWITCH} needs START_SIDE off")
    if model._v41_enters_inside:
        raise ValueError(f"{SWITCH} needs PP_ROUND_AS to keep cut {first}")
    if layer.engram is not None or first in model.aux_hidden_state_layers:
        raise ValueError(f"{SWITCH} needs layer {first} to start with attention")
    if buffers is None or tuple(buffers.tensors) != plan.receives:
        raise ValueError(f"{SWITCH} needs runner buffers {plan.receives} at {first}")
    at = HopTensors(**{k: t[:ROWS] for k, t in buffers.tensors.items()})
    return Entry(
        FirstLayer(
            layer.attn_norm.weight,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
        ),
        at,
    )


def _next(turns: _Turns) -> int:
    if turns.number >= 2**31 - 1:
        raise OverflowError(f"{SWITCH} exhausted its signed turn word")
    return turns.next()


def _check(code: int, operation: str) -> None:
    if code:
        raise RuntimeError(f"{SWITCH} {operation} failed with CUDA {code}")


class EnterSend:
    def __init__(self, rank: int, pp: dist.ProcessGroup, partner: int) -> None:
        self.rank, self.lib = rank, Library.get()
        self.direct, self.block, self.landing = open_send_rail(
            pp, partner, input_first=True
        )
        norm = pair(pp, None, partner)
        if (
            not isinstance(norm, torch.Tensor)
            or norm.shape != (5120,)
            or norm.dtype != torch.float32
        ):
            raise ValueError(f"{SWITCH} needs the receiving layer's FP32 norm")
        self.norm = norm.cuda()
        self.turns = _Turns(self.block.view[1:2], [self.block.view[:1]])

    def __call__(self, tensors: HopTensors) -> None:
        hidden, rows, keys, pre, packed = tensors.pointers()
        if packed is not None:
            raise ValueError(f"{SWITCH} cannot carry packed Engram rows")
        n = _next(self.turns)
        first = collapse_hc(tensors.hidden, tensors.pre, self.norm)
        slot = self.landing + self.turns.slot * self.lib.landing
        _check(
            self.lib.lib.v41enter_send(
                self.rank,
                first.data_ptr(),
                pre,
                rows,
                keys,
                hidden,
                slot,
                n,
                torch.cuda.current_stream().cuda_stream,
            ),
            "send",
        )
        logger.info_once("%s ran: sent input then residual", SWITCH, scope="process")


class Entered(dict[str, torch.Tensor]):
    """Already in the runner's buffers. A second copy would read too soon."""


@dataclass(frozen=True)
class Opening:
    owner: EnterTake
    posted: Coming[None]

    def mixes(self) -> Mix:
        self.posted.here()
        self.owner.finish(rest=True)
        layer = self.owner.entry.layer
        return hc_mixes(self.owner.entry.at.hidden, layer.fn, layer.scale, layer.base)


class EnterTake:
    """Both branches are part of the same forward. No additional graph."""

    def __init__(
        self,
        rank: int,
        pp: dist.ProcessGroup,
        tp: dist.ProcessGroup,
        partner: int,
        entry: Entry,
    ) -> None:
        self.entry, self.lib = entry, Library.get()
        hidden, rows, keys, pre, packed = entry.at.pointers()
        if packed is not None:
            raise ValueError(f"{SWITCH} requires Engram 14 on X")
        self.direct, self.block, landing, relays = open_take_rail(
            rank, pp, tp, partner, self.lib.landing, self.lib.relay, input_first=True
        )
        pair(pp, entry.layer.norm.detach().cpu(), partner)
        self.turns = _Turns(self.block.view[1:2], [])
        device = entry.at.hidden.device
        self.input = torch.zeros(ROWS, 5120, dtype=torch.float16, device=device)
        self.turn = torch.zeros(1, dtype=torch.int32, device=device)
        self.take = _Take(
            rank,
            self.turn.data_ptr(),
            landing,
            (ct.c_void_p * CARDS)(*relays),
            self.input.data_ptr(),
            pre,
            rows,
            keys,
            hidden,
            self.block.ptr,
            self.block.ptr + 4,
            WAIT_SECONDS * _CLOCK_HZ,
        )

    def post(self, rest: bool) -> None:
        _check(
            self.lib.lib.v41enter_post(
                ct.byref(self.take), rest, torch.cuda.current_stream().cuda_stream
            ),
            "post residual" if rest else "post input",
        )

    def finish(self, rest: bool) -> None:
        _check(
            self.lib.lib.v41enter_finish(
                ct.byref(self.take), rest, torch.cuda.current_stream().cuda_stream
            ),
            "gather residual" if rest else "gather input",
        )

    def __call__(self, recorded: bool) -> Entered:
        self.turn.fill_(_next(self.turns))
        if not recorded:
            for rest in (False, True):
                self.post(rest)
                self.finish(rest)
        at = self.entry.at
        result = Entered(hidden=at.hidden, pre=at.pre)
        if at.kv_rows is not None and at.index_keys is not None:
            result.update(kv_rows=at.kv_rows, index_keys=at.index_keys)
        logger.info_once("%s ran: receiving six rows", SWITCH, scope="process")
        return result

    def by_hand(self) -> None:
        """Warmup and six-row graphs reached without a decode hop."""
        self.turn.zero_()
        at = self.entry.at
        self.input.copy_(collapse_hc(at.hidden, at.pre, self.entry.layer.norm))

    def begin(self, hidden: torch.Tensor, side: Beside) -> Opening:
        if hidden.data_ptr() != self.entry.at.hidden.data_ptr():
            raise RuntimeError(f"{SWITCH} capture changed the runner's residual")
        self.post(rest=False)
        self.finish(rest=False)
        return Opening(self, side.launch(lambda: self.post(rest=True)))


def put_in_place(
    buffers: dict[str, torch.Tensor],
    received: dict[str, torch.Tensor],
    rows: int,
    enters: EnterTake | None,
    recorded: bool,
) -> dict[str, torch.Tensor]:
    if isinstance(received, Entered):
        return received
    handed = {k: v[:rows].copy_(received[k][:rows]) for k, v in buffers.items()}
    if enters is not None and recorded and rows == ROWS:
        enters.by_hand()
    return handed
