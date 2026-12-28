# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent reads within one captured six-row forward.

The fork follows the previous consumer on the main stream. This also orders
reuse of side-stream allocations across replays of the shared graph pool.
Join before the first consumer or in-place write to an input, whichever
comes first. A void round replays both edges just like an accepted round.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

T = TypeVar("T")


@dataclass(frozen=True)
class Coming(Generic[T]):
    value: T
    ready: torch.cuda.Event

    def here(self) -> T:
        torch.cuda.current_stream().wait_event(self.ready)
        return self.value


class Beside:
    def __init__(self) -> None:
        self.stream = torch.cuda.Stream()

    def launch(self, make: Callable[[], T]) -> Coming[T]:
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            return Coming(make(), self.stream.record_event())
