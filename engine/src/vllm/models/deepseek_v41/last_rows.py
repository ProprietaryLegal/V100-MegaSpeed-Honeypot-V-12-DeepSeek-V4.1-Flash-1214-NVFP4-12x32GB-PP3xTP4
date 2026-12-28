# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The rows still read after each layer of a V4.1 prompt.

Layer 20 writes every compressed latent and index key. Y sends all of them
to P, but only the suffix of its residual that layer 28 will read. A layer
stores the window keys of its *input* before cutting its queries. Even a
layer with zero outputs can have keys that the next chunk needs.

Work backwards from all 256 saved keys of layer 39 (input 39) and the
sample (output 39). Each earlier layer adds 127 predecessors. This covers
the three draft taps too, including the 128 rows before a resumed anchor.
The live interval is absolute, independent of where the scheduler cuts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from vllm import envs

KNOB: Final = "VLLM_V41_LAST_ROWS"
SOURCE: Final = 20
BOUNDARY: Final = 28
LAYERS: Final = 40
RING: Final = 256
REACH: Final = 127
PASS: Final = 64
MIN_ROWS: Final = 17  # smaller steps use the short attention or a graph


def enabled() -> bool:
    value = envs.VLLM_V41_LAST_ROWS
    if value not in ("0", "cone"):
        raise ValueError(f"{KNOB} takes 0 or cone, got {value!r}")
    return value == "cone"


def floor(layer: int, prompt: int) -> int:
    """First live output position, including the saved ring of the last layer."""
    if not SOURCE <= layer < LAYERS or prompt < 0:
        raise ValueError(f"{KNOB}: layer {layer}, prompt {prompt}")
    need = 1 if layer == LAYERS - 1 else RING + REACH * (LAYERS - 2 - layer)
    return max(0, prompt - need)


def live(layer: int, start: int, rows: int, prompt: int) -> int:
    """Count outputs in [start, start+rows) with a later reader."""
    if start < 0 or rows <= 0:
        raise ValueError(f"{KNOB}: layer {layer}, {rows} rows at {start} of {prompt}")
    return min(rows, max(0, start + rows - floor(layer, prompt)))


def shortened(rows: int, keep: int) -> bool:
    """The last singleton pass, if any, keeps cuBLAS's own sum order."""
    return 2 * PASS <= keep < rows and keep % PASS == int(rows % PASS == 1)


@dataclass(frozen=True, slots=True)
class Cut:
    """An eager forward. Counts include padding to a whole pass."""

    rows: int
    given: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            self.rows < MIN_ROWS
            or len(self.given) != LAYERS - SOURCE
            or not all(
                0 <= k <= n and (k == self.rows or k == 0 or shortened(self.rows, k))
                for n, k in zip((self.rows, *self.given[:-1]), self.given, strict=True)
            )
        ):
            raise ValueError(f"{KNOB}: {self.rows} rows cannot give {self.given}")

    def of(self, layer: int) -> int:
        return self.rows if layer < SOURCE else self.given[layer - SOURCE]

    @property
    def stop(self) -> int | None:
        """Last attention to run, without its experts. None runs to the head."""
        return SOURCE + self.given.index(0) if self.given[-1] == 0 else None

    @property
    def residual(self) -> int:
        return self.of(BOUNDARY - 1)


def plan(start: int, rows: int, prompt: int) -> Cut | None:
    """None keeps the ordinary shape, including decode and graph replays.

    Round a nonempty suffix up to a pass. Extra leading outputs of a pass
    can depend on absent keys. Only the interval in live() is guaranteed.
    """
    if min(start, prompt) < 0 or rows <= 0:
        raise ValueError(f"{KNOB}: {rows} rows at {start} of {prompt}")
    if start >= prompt or rows < MIN_ROWS:
        return None

    def physical(n: int) -> int:
        # Keep the >64-row multiply used by the uncut prompt (TURN_ROWS).
        if not n:
            return 0
        tail = int(rows % PASS == 1)
        return min(rows, max(2, (n - tail + PASS - 1) // PASS) * PASS + tail)

    given = tuple(physical(live(i, start, rows, prompt)) for i in range(SOURCE, LAYERS))
    return None if given[-1] == rows else Cut(rows, given)
