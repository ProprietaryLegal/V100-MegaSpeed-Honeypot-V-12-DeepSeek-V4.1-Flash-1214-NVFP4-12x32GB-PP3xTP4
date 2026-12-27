# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TWICE in three stages: what boards Y and P run of a round that is run twice.

The add-on's layers 24 to 35 lie on two boards: 24 to 27 on Y (layers 14 to 27), 28 to 35 on P (28 to 39). ``Middle`` and
``Last`` hold each board's share: the states it keeps, and the pieces of work between two hand-overs. A piece reads and writes
tensors that stay at their place, so it can be recorded. The mathematics between two passes is the core's (think_twice.py), and so
are the corrected layers (think_twice_round.py; ``BoardLayers`` runs this board's part of them). Passes are counted as there: 0 is
the plain one, 1 and 2 have corrections.

Pass 0 is today's forward of the board, unchanged. While its graph is recorded, the model's layer loop calls ``at`` before each
layer (``DeepseekV41Model.twice_at``): on Y it copies the state that enters layer 24 (the anchor); on P it copies the state that
enters layer 36 and ends the forward there. The graphs of every other round are recorded without it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final, Protocol

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41.think_twice import AddOn, Chosen
from vllm.models.deepseek_v41.think_twice_round import ThinkTwiceRounds, places

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.model import DeepseekV41Model

logger = init_logger(__name__)

ROWS: Final = 6
CORE: Final = range(24, 36)
CODA: Final = range(36, 40)


class Corrected(Protocol):
    """The corrected layers of one board and what lies between two passes. States are FP32 [6, 4, hidden], whole on every card; ``pre``
    is FP32 [6, 4]."""

    def enter(self, anchor: Tensor, before: Tensor, number: int) -> Tensor:
        """What enters the core for pass ``number``: a new tensor, from what entered it first and what the pass before left."""

    def choose(self, states: list[Tensor], pres: list[Tensor], ids: Tensor) -> Chosen:
        """What enters layer 36: for a row inside thinking the last pass, for any other the first one to the bit."""

    def core(self, hidden: Tensor, pre: Tensor, number: int) -> tuple[Tensor, Tensor]:
        """This board's part of layers 24 to 35 with the windows of pass ``number``: the state and ``pre`` behind it. ``hidden`` may
        be written over."""

    def coda(self, hidden: Tensor, pre: Tensor, on: Tensor, taps: list[Tensor]) -> Tensor:
        """Layers 36 to 39, which have one window: the model's output. ``on`` [6, 1] says which rows take the corrections, ``taps``
        takes what the drafter reads."""

    def catch_up(self, slot: int, first: int, count: int) -> None:
        """Copies rows ``first`` to ``first + count - 1`` of a slot's first windows into those of every later pass."""


class BoardLayers(ThinkTwiceRounds):
    """The core's layers for a board that holds only a part of them. Its own ``round`` is for one board and is not used here."""

    def __init__(self, model: DeepseekV41Model, addon: AddOn, positions: Tensor) -> None:
        own = range(model.start_layer, model.end_layer)
        part = range(max(own.start, addon.core.start), min(own.stop, addon.core.stop))
        if tapped := sorted(set(model.aux_hidden_state_layers) & {*part, addon.coda.start}):
            raise ValueError(f"VLLM_V41_TWICE: the drafter reads layers {tapped}, which run more than once")
        slots = model.v41_slots
        if slots is None or not set(part) <= set(slots.ring_layers()):
            raise ValueError("VLLM_V41_TWICE needs VLLM_V41_MULTI_SEQ=1 and VLLM_V41_WINDOW_RING=1")
        if envs.VLLM_V41_TWICE6:  # a missing or wrong library ends the start, not the first chat (as in the core's ``load``)
            from vllm.model_executor.kernels import v41twice6_bind

            v41twice6_bind.library()
        if envs.VLLM_V41_TWICE_MIX:
            from vllm.model_executor.kernels import v41twicemix_bind

            v41twicemix_bind.library()
            if addon.stop is not None:
                raise ValueError("VLLM_V41_TWICE_MIX has no stop rule: one of the two only")
        self.model, self.positions = model, positions[:ROWS]
        self.addon = replace(addon.to(positions.device, own), core=part)
        # [slot][layer]: the windows of every round. While a slot is not bound the model's layers do not name them.
        self.first = [dict(zip(slots.ring_layers(), slots.rings(slot), strict=True)) for slot in range(slots.num_slots)]
        # [slot][further pass][layer of this board's part]
        self.rings = [[[torch.zeros_like(first[i]) for i in part] for _ in addon.mixers] for first in self.first]
        logger.info(
            "VLLM_V41_TWICE active: %s, %s, layers %d-%d again on this board, %.1f MiB of corrections and %.1f MiB of windows on this card",
            addon.folder.name, addon.how, part.start, part.stop - 1, self.addon.nbytes() / 2**20,
            sum(r.nbytes for slot in self.rings for one in slot for r in one) / 2**20,
        )

    def enter(self, anchor: Tensor, before: Tensor, number: int) -> Tensor:
        return self._enter(anchor, before, self.addon.mixers[number - 1])

    def choose(self, states: list[Tensor], pres: list[Tensor], ids: Tensor) -> Chosen:
        return self._choose(states, pres, ids)

    def core(self, hidden: Tensor, pre: Tensor, number: int) -> tuple[Tensor, Tensor]:
        part = self.addon.core
        with self._corrected(part, None, self.rings[self.model.v41_slots.current][number - 1]):
            return self._run(part, hidden, pre, positions=self.positions, auxiliary=[])

    def coda(self, hidden: Tensor, pre: Tensor, on: Tensor, taps: list[Tensor]) -> Tensor:
        with self._corrected(self.addon.coda, on, None):
            return self._run(self.addon.coda, hidden, pre, positions=self.positions, auxiliary=taps)

    def catch_up(self, slot: int, first: int, count: int) -> None:
        for second in self.rings[slot]:
            for i, ring in zip(self.addon.core, second, strict=True):
                for place in places(range(first, first + count)):
                    ring[place].copy_(self.first[slot][i][place])


class Kept:
    """A state and its ``pre`` at a fixed place."""

    def __init__(self, hidden: int, device: torch.device) -> None:
        self.hidden = torch.zeros(ROWS, 4, hidden, dtype=torch.float32, device=device)
        self.pre = torch.zeros(ROWS, 4, dtype=torch.float32, device=device)

    def keep(self, hidden: Tensor, pre: Tensor) -> None:
        if hidden.shape != self.hidden.shape or pre.shape != self.pre.shape:
            raise RuntimeError(f"think twice: a state of {tuple(hidden.shape)}, {tuple(pre.shape)}; a round has {ROWS} rows")
        self.hidden.copy_(hidden)
        self.pre.copy_(pre)


class Middle:
    """Board Y."""

    def __init__(self, addon: AddOn, corrected: Corrected, hidden: int, device: torch.device) -> None:
        self.addon, self.corrected = addon, corrected
        self.anchor, self.left, self.out = (Kept(hidden, device) for _ in range(3))

    def at(self, layer: int, hidden: Tensor, pre: Tensor) -> Tensor | None:
        if layer == CORE.start:
            self.anchor.keep(hidden, pre)
        return None

    def again(self, number: int) -> None:
        """Pass ``number`` on this board: from ``left`` to ``out``. It starts with the anchor's ``pre``, as the authors' does."""
        entry = self.corrected.enter(self.anchor.hidden, self.left.hidden, number)
        self.out.keep(*self.corrected.core(entry, self.anchor.pre, number))


class Last:
    """Board P. ``ids`` are the round's tokens where the runner puts them for every round."""

    def __init__(self, addon: AddOn, corrected: Corrected, hidden: int, device: torch.device, ids: Tensor) -> None:
        self.addon, self.corrected, self.ids = addon, corrected, ids[:ROWS]
        self.came = Kept(hidden, device)
        self.states = [Kept(hidden, device) for _ in range(addon.how.passes)]

    def at(self, layer: int, hidden: Tensor, pre: Tensor) -> Tensor | None:
        if layer != CODA.start:
            return None
        self.states[0].keep(hidden, pre)
        return self.states[0].hidden

    def again(self, number: int) -> None:
        """Pass ``number`` on this board: from ``came`` to its own state."""
        came = self.came
        # The corrected layers may write a state in place, and ``came`` belongs to the hand-over.
        self.states[number].keep(*self.corrected.core(came.hidden.clone(), came.pre, number))

    def finish(self) -> tuple[Tensor, list[Tensor]]:
        """The exit rule and layers 36 to 39, once: the model's output and what the drafter reads."""
        taps: list[Tensor] = []
        start = self.corrected.choose([s.hidden for s in self.states], [s.pre for s in self.states], self.ids)
        return self.corrected.coda(start.hidden, start.pre, start.on, taps), taps
