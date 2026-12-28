# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_READ_HALF in a worker: what the switch needs of the server, the two ways
between the first board and the
last, and this board's side of it. What a step does is
models/deepseek_v41/read_half_run.py, the why read_half.py.

Each direction uses its own PP_BULK stream and landing buffer, 3.5 MiB on each
card of the last board and 10 on the first. The matrices of layers 1 to 13 go
over once, here, by the hosts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypeVar

from vllm import envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import read_half
from vllm.models.deepseek_v41.read_half import KNOB
from vllm.models.deepseek_v41.read_half_run import About, FirstBoard, LastBoard
from vllm.v1.worker.gpu.v41_bulk import BulkSend, BulkTake
from vllm.v1.worker.gpu.v41_hop import pair

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.model import DeepseekV41Model
    from vllm.models.deepseek_v41.parts import Parts
    from vllm.models.deepseek_v41.store_worker import StoreWorker
    from vllm.v1.core.sched.v41_store import MarkSaveOp
    from vllm.v1.worker.gpu.v41_pp_handoff import LeanHandoff

logger = init_logger(__name__)

# Each of these decides what a chunk looks like between two layers, or whose rows of a
# sum are read.
_ON: Final = (
    "HC_ROWS",
    "EDGE_ROWS",
    "NORM_ROWS",
    "QKV_ROWS",
    "STEP_ROPE",
    "SKIP_SPLIT",
    "ENGRAM_QUICK",
)
_AS: Final = (
    ("READ_SLICES", "30"),
    ("MHC_PREFILL", "1"),
    ("PP_BULK", "1"),
    ("HC_FUSED", "1"),
    ("WINDOW_RING", "1"),
    ("PROMPT_CACHE", "3"),
    ("ROWS_EXCHANGE", "1"),
    ("INDEX_PUSH", "1"),
    ("INDEX_LONG", "1"),
)


def faults(model: DeepseekV41Model, max_rows: int) -> list[str]:
    """Why this server cannot read that way (empty: it can)."""

    def value(name: str) -> object:
        return getattr(envs, f"VLLM_V41_{name}")

    stage, shared = model.stage, model._v41_shared
    found = [f"VLLM_V41_{name}=1 is needed" for name in _ON if value(name) is not True]
    found += [
        f"VLLM_V41_{name}={want} is needed, not {value(name)!r}"
        for name, want in _AS
        if value(name) != want
    ]
    edges = [0, *(sum(read_half.STAGES[: k + 1]) for k in range(len(read_half.STAGES)))]
    if stage.stages != len(read_half.STAGES) or (stage.first, stage.stop) not in zip(
        edges, edges[1:]
    ):
        found.append(
            f"{stage.stages} stages, this one of layers {stage.first} to "
            f"{stage.stop - 1}"
        )
    ratios = model.config.compress_ratios
    if tuple(ratios[i] for i in read_half.SERVED) != (
        0,
        *[read_half.RATIO] * (len(read_half.SERVED) - 1),
    ):
        found.append("the first board's keys are compressed in another way")
    store = shared.store
    if not getattr(store, "paged", False):
        found.append(
            "the chats have no pages of their own (VLLM_V41_PACKED_KV, "
            "VLLM_V41_KV_PAGES)"
        )
    elif stage.is_first and any(
        store.hot_rows[s] * read_half.RATIO < store.max_len for s in read_half.SOURCES
    ):
        found.append(
            f"a chat of {store.max_len} tokens has rows that are not on the card"
        )
    if max_rows < read_half.CHUNK:
        found.append(f"a chunk has at most {max_rows} rows")
    return found


def open_read_half(
    model: DeepseekV41Model, rounds: LeanHandoff
) -> FirstBoard | LastBoard | None:
    """The first board and the last at the same time, once the matrices are loaded. None
    on a board between them."""
    found = faults(model, rounds.max_rows)
    if found:
        raise ValueError(f"{KNOB}=1: " + "; ".join(found))
    pp, side = rounds.pp, None
    if model.stage.is_first:
        partner = pp.ranks[-1]
        pair(pp.cpu_group, About.of(model), partner)
        out = BulkSend(pp.cpu_group, partner)
        side = FirstBoard(
            model, out, BulkTake(pp.cpu_group, partner, [read_half.ANSWER_BYTES])
        )
    elif model.stage.is_last:
        partner = pp.ranks[0]
        about = pair(pp.cpu_group, None, partner)
        assert isinstance(about, About)
        into = BulkTake(pp.cpu_group, partner, read_half.largest())
        side = LastBoard(model, BulkSend(pp.cpu_group, partner), into, about)
    logger.info(
        "%s=1 active (stage %d, TP rank %d)",
        KNOB,
        pp.rank_in_group,
        rounds.tp.rank_in_group,
    )
    return side


_T = TypeVar("_T")


def protect_mark(
    worker: StoreWorker, chat: str, mark: MarkSaveOp, forward: Parts[_T]
) -> Parts[_T]:
    """A mark saves whole pages. Preserve the unused rows in X's last page.

    A later chunk can write those rows after piece zero but before this save.
    Piece 13 runs alone on the same stream and the mark copy is synchronous.
    Put the later rows back before any other piece can run.
    """
    block, used = divmod(mark.prompt_end, worker.geometry.block_size)
    if not used:
        return (yield from forward)

    # The fused loop announces its length before layer zero touches the
    # window. Seat needs that header too. Save only after the first piece.
    header = next(forward)
    if header != (0, read_half.PIECES):
        raise read_half.Fault(f"{KNOB}: mark at {mark.prompt_end}, header {header}")
    yield header
    first = next(forward)
    (name,) = worker.page_groups
    physical = worker.blocks.of(chat, worker.page_groups[name])[block]
    page = worker.pages[name][physical].view(worker.geometry.block_size, -1)
    tail = page[used:]
    original = tail.clone()
    for done in range(1, read_half.PIECES):
        point = first if done == 1 else next(forward)
        if point != (done, read_half.PIECES):
            raise read_half.Fault(
                f"{KNOB}: mark at {mark.prompt_end}, piece {done} saw {point}"
            )
        yield point
    later = tail.clone()
    try:
        tail.copy_(original)
        return (yield from forward)
    finally:
        tail.copy_(later)
