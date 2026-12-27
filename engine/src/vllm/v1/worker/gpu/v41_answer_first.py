# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ANSWER_FIRST: on the last board a prompt's end answers first, and copies to the host behind its answer.

When a prompt has run its last layer, the last board copies the chat's window to host memory (the rings: a later request starts from
them), lets the store save what the forward added, samples, drafts, and copies the drafter's pages. The first token and its drafts read
none of the three copies, yet they wait for all of them: the copies block the worker's one thread, and the answer leaves at the step's
end. MEASURED in the recording of today's kit, about 900 new tokens on about 130K: 3.5 ms of rings and 1.7 of the save before the head, 0.7 of
pages before the answer; with VLLM_V41_DRAFT_WINDOW_FIRST also the drafter's late rows, about 7.6 of 8.9.

With the switch they are put off, and ``run`` does them right behind the answer, before the worker looks at its next message. The next
round reaches this board only when it has passed the others. What the copies read stands still meanwhile: the rings, the index rows and
the host rows of a slot are written by its forwards alone, the drafter's pages by its proposals alone, and both are steps of this same
thread. A caller without the worker's loop (the warm-up) finds the copies done at the start of its next step.

The late rows are launched first; the rings are copied beside them on the stream that carries the answers.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Final

import torch

from vllm.logger import init_logger
from vllm.v1.worker.gpu.async_utils import stream

logger = init_logger(__name__)
SWITCH: Final = "VLLM_V41_ANSWER_FIRST"
Work = Callable[[], None]


@dataclass(frozen=True)
class Nothing:
    pass


@dataclass(frozen=True)
class Ended:
    """A prompt's last forward is launched; it has not been sampled yet."""

    copies: Work  # the rings, then the store's save


@dataclass(frozen=True)
class Answered:
    """Token and drafts are made; the step returns them next."""

    copies: Work
    rows: Work  # the drafter's late rows
    pages: Work  # the drafter's pages, once the late rows are launched


class AnswerFirst:
    def __init__(self, main: torch.cuda.Stream, side: torch.cuda.Stream) -> None:
        self.main, self.side = main, side
        self.state: Nothing | Ended | Answered = Nothing()
        self.ran = 0
        logger.info("%s=1 active: a prompt's end copies to the host behind its answer", SWITCH)

    def prompt_ended(self, copies: Work) -> None:
        if not isinstance(self.state, Nothing):
            raise RuntimeError(f"{SWITCH}: a prompt ended before the last one's copies ran ({type(self.state).__name__})")
        self.state = Ended(copies)

    def drafted(self, rows: Work, pages: Work) -> None:
        """Once a step's drafts are on their way: what the step would do now, unless it ended a prompt."""
        if not isinstance(self.state, Ended):
            rows()
            pages()
            return
        # What the copies beside the late rows read is written by now on the board's stream.
        self.side.wait_stream(self.main)
        self.state = Answered(self.state.copies, rows, pages)

    def beside(self) -> AbstractContextManager[None]:
        """For copies of what the forward wrote: they pass the late rows."""
        return stream(self.side, self.main)

    def run(self) -> None:
        """The worker's loop calls it behind every message, and every step at its start."""
        if not isinstance(self.state, Answered):
            return
        due, self.state = self.state, Nothing()
        due.rows()
        due.copies()
        due.pages()
        self.ran += 1

    def begin_step(self) -> None:
        self.run()
        if isinstance(self.state, Ended):
            raise RuntimeError(f"{SWITCH}: a step begins, and the prompt that ended before it was never sampled")
