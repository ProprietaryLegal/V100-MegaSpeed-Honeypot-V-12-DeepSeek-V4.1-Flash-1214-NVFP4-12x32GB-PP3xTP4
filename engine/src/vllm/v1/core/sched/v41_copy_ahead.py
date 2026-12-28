# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Send at most two extra rounds when a lone chat copies its own text.

A match covers confirmed tokens and all five guesses. The next six tokens
supply the inputs for the following round. The scheduler checks the returned
bonus as well as the five guesses before accepting that start.

The scheduler owns the queue, oldest first. Workers act on SchedulerOutput.
Idle becomes watching when a lone chat repeats eight confirmed tokens.
A match including all five guesses starts a flight. Correct answers
shorten it to one watched round, then to idle.
A mismatch leaves the chat broken until Again starts a new watched round.
Void answers still arrive in order and are discarded before their draws
can affect later decisions.

An end token, stop string, length limit, abort or shutdown ends the chat.
Company, prompt chunks and pauses block new early starts. Already queued
rounds still finish. The read lanes drain before preemption, and writing
rounds create no saves.
"""

from __future__ import annotations

import enum
from collections import deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams

logger = init_logger(__name__)

KNOB = "VLLM_V41_COPY_AHEAD"
MATCHES = (
    "0",
    "8",
    "12",
    "16",
    "24",
    "32",
)  # confirmed tokens that must match before the guesses; 0: off
ROWS = 6  # a round: the last token and five guesses
BOARDS = 3  # rounds under way at most, one a board
ROOM = 24  # the rounds in flight and a plain round
FREE_BLOCKS = 64  # keep an early start from forcing preemption
DEAD = 129279  # live_rows.DEAD: a guess the drafter does not stand behind

Tokens = tuple[int, int, int, int, int, int]


class Fault(RuntimeError):
    """The rounds in flight are not what this state machine allows."""


def match_length(value: str) -> int:
    if value not in MATCHES:
        raise ValueError(f"{KNOB} must be one of {', '.join(MATCHES)}, got {value!r}")
    return int(value)


def start_problems(
    boards: int,
    guesses: int,
    read_slices: bool,
    accept_shard: bool,
    token_i32: bool,
    hot_decode: bool,
    lookup: bool,
    multi_rows: bool,
    draft_cut: bool,
    async_scheduling: bool,
) -> list[str]:
    """Why a server with the switch on may not start (empty: it may)."""
    problems = []
    if boards != BOARDS:
        problems.append(f"{boards} pipeline stages (three is what it was built for)")
    if guesses != ROWS - 1:
        problems.append(f"{guesses} guesses a round")
    if not read_slices:
        problems.append(
            "VLLM_V41_READ_SLICES is off (it keeps a chat from being set back with "
            "a round in flight)"
        )
    if not accept_shard:
        problems.append("VLLM_V41_ACCEPT_SHARD is off")
    if not token_i32:
        problems.append("VLLM_V41_TOKEN_I32 is off")
    if not hot_decode:
        problems.append(
            "VLLM_V41_ATTN_HOT_DECODE is off (rows written ahead need the whole "
            "chat on the card)"
        )
    if lookup:
        problems.append("VLLM_V41_LOOKUP changes a round's guesses on the card")
    if multi_rows:
        problems.append("VLLM_V41_MULTI_ROWS")
    if draft_cut:
        problems.append("VLLM_DSPARK_CUT_MODE")
    if async_scheduling:
        problems.append("async scheduling")
    return problems


# SchedulerOutput.v41_round carries explicit inputs or None for ordinary rounds.
@dataclass(frozen=True)
class Behind:
    """
    Sent while the chat's round at ``start - 6`` is unanswered. It counts on that
    round keeping all six rows and writing ``tokens[0]`` itself; ``tokens[1:]`` are
    its guesses, from the copy.
    """

    chat: str
    start: int
    tokens: Tokens


@dataclass(frozen=True)
class Again:
    """
    The first round behind one that was not as counted on. ``after``: where that round
    started; every round sent since is void. ``tokens[1:]`` are the guesses the
    drafter made behind it.
    """

    chat: str
    start: int
    tokens: Tokens
    after: int

    def __post_init__(self) -> None:
        if not 1 <= self.start - self.after <= ROWS:
            raise Fault(
                f"{KNOB}: a round at {self.after} cannot be followed at {self.start}"
            )
        if -1 in self.tokens:
            raise Fault(f"{KNOB}: {self.chat} at {self.start} repeats a placeholder")


Explicit = Behind | Again


# -- what an answer means
@dataclass(frozen=True)
class Plain:
    """Nothing was sent behind it: today's way."""


@dataclass(frozen=True)
class AsCounted:
    """
    All six rows were kept and its own token is the next round's first: that round is
    right so far.
    """


@dataclass(frozen=True)
class Broken:
    """The ``void`` rounds sent behind it are to be thrown away."""

    void: int


@dataclass(frozen=True)
class Void:
    """The answer of a round that was thrown away."""


Answer = Plain | AsCounted | Broken | Void


# -- the copy
class Source(enum.Enum):
    NOT_ASKED = enum.auto()  # the newest round has not been looked at
    NONE = enum.auto()  # it has: no copy, or the copy ends here


def copy_distance(text: np.ndarray, guesses: Sequence[int], match: int) -> int | None:
    """
    ``text`` (the confirmed tokens) and then ``guesses``: how far back the latest
    earlier place lies that ends with the same ``match`` + len(guesses) tokens. None:
    there is none.
    """
    n, g = len(text), len(guesses)
    if n < match + 1:
        return None
    want = text[n - match :]
    m = match + g
    if g:
        want = np.concatenate((want, np.asarray(guesses, dtype=text.dtype)))
        # Include matches where the passage repeats in fewer than g tokens.
        tail = np.concatenate((text[max(0, n - m) :], want[match:]))
        for d in range(1, g + 1):
            end = len(tail) - d
            if (
                end >= m
                and tail[end - 1] == want[-1]
                and np.array_equal(tail[end - m : end], want)
            ):
                return d
    if n < m:
        return None
    # Search one byte per possible start, nearest first. Each failed check
    # rules out every start with the same mismatch. Each pass fixes another
    # offset for all survivors, so even repetitive text needs at most m scans.
    # With no guesses the last possible match is the suffix itself. Exclude
    # just that position, retaining even a repetition one token back.
    fits = text[m - 1 : n if g else n - 1] == want[-1]
    while (at := fits.tobytes().rfind(b"\x01")) >= 0:
        wrong = np.flatnonzero(text[at : at + m] != want)
        if not len(wrong):
            return n + g - (at + m)
        i = int(wrong[0])
        fits &= text[i : i + len(fits)] == want[i]
    return None


def wants_drafts(text: np.ndarray) -> bool:
    """Ask one round ahead on eight repeated confirmed tokens.

    Every supported match is at least this long. Thus a round that can
    start a flight also returns the guesses needed if that flight breaks.
    """
    return copy_distance(text, (), 8) is not None


def is_plain(params: SamplingParams | None) -> bool:
    """
    The rounds of a chat with these settings are checked by VLLM_V41_ACCEPT_SHARD's
    one launch (dspark/v41.py, ``_accept_from_shards``): greedy, or drawn at a
    temperature and nothing else.
    """
    if params is None:
        return False
    return (
        params.structured_outputs is None
        and params.logprobs is None
        and params.prompt_logprobs is None
        and not params.logprob_token_ids
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words_token_ids
        and params.min_tokens == 0
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1.0
        and params.frequency_penalty == 0.0
        and params.presence_penalty == 0.0
        and (
            params.temperature == 0.0
            or (params.top_k <= 0 and params.top_p == 1.0 and params.min_p == 0.0)
        )
    )


# -- the rounds in flight
@dataclass
class _Round:
    output: object  # the step it was sent in, compared by identity
    start: int
    tokens: Tokens
    void: bool = False


@dataclass
class Tally:
    """One chat's counts, for one line in the log when it ends."""

    flights: int = 0
    early: int = 0  # rounds sent early
    right: int = 0  # of them, those whose round before was as counted on
    void: int = 0


@dataclass
class CopyAhead:
    """
    The rounds of the one chat that writes alone. The scheduler calls ``early`` before
    a step, ``sent`` after it and ``answered`` with every answer; the numbers it keeps
    for the chat (computed rows, placeholders) are its own to move.
    """

    match: int
    log: Callable[[str], None] = logger.info
    chat: str | None = field(default=None, init=False)
    rounds: deque[_Round] = field(default_factory=deque, init=False)
    source: Source | int = field(
        default=Source.NOT_ASKED, init=False
    )  # an int: the copy lies so many tokens back
    after: int | None = field(
        default=None, init=False
    )  # state broken: where the round that failed started
    tally: Tally = field(default_factory=Tally, init=False)

    def __post_init__(self) -> None:
        if str(self.match) not in MATCHES[1:]:
            raise ValueError(f"{KNOB}: a match of {self.match} tokens")

    # -- before a step
    def early(
        self, chat: str, text: np.ndarray, last_row: int, ends: Collection[int]
    ) -> Behind | None:
        """
        The round to send now behind the chat's newest one; None: there is none.
        ``text``: the confirmed tokens; ``last_row``: the last row the chat may ever
        have; ``ends``: the tokens that end it.
        """
        if (
            chat != self.chat
            or not self.rounds
            or self.after is not None
            or len(self.rounds) >= BOARDS
        ):
            return None
        newest = self.rounds[-1]
        if newest.void:
            raise Fault(f"{KNOB}: the newest round is void and the chat is not broken")
        if self.source is Source.NOT_ASKED:
            if len(text) != newest.start + 1:
                raise Fault(
                    f"{KNOB}: {len(text)} confirmed tokens behind a round at "
                    f"{newest.start}"
                )
            found = copy_distance(text, newest.tokens[1:], self.match)
            self.source = Source.NONE if found is None else found
        if isinstance(self.source, Source):
            return None
        start = newest.start + ROWS
        tokens = self._copied(text, start, self.source)
        if start + ROOM > last_row or DEAD in tokens or any(t in ends for t in tokens):
            self.source = Source.NONE
            return None
        return Behind(chat, start, tokens)

    def _copied(self, text: np.ndarray, start: int, distance: int) -> Tokens:
        """
        The six tokens at ``start``, each the one ``distance`` places before it: in
        the confirmed text, in a round in flight, or among these six.
        """
        new: list[int] = []
        for at in range(start - distance, start - distance + ROWS):
            if at < len(text):
                new.append(int(text[at]))
            elif at < start:
                new.append(
                    next(
                        r.tokens[at - r.start]
                        for r in self.rounds
                        if not r.void and r.start <= at < r.start + ROWS
                    )
                )
            else:
                new.append(new[at - start])
        a, b, c, d, e, f = new
        return a, b, c, d, e, f

    # -- after a step
    def must_repeat(self, chat: str) -> bool:
        """State broken: the chat's next round goes out as ``Again``."""
        return chat == self.chat and self.after is not None

    def sent_early(self, output: object, early: Behind) -> None:
        if (
            early.chat != self.chat
            or not self.rounds
            or early.start != self.rounds[-1].start + ROWS
        ):
            raise Fault(f"{KNOB}: {early.chat} at {early.start} is behind no round")
        self.tally.flights += sum(not r.void for r in self.rounds) == 1
        self.tally.early += 1
        self.rounds.append(_Round(output, early.start, early.tokens))

    def sent_again(
        self, output: object, chat: str, start: int, tokens: Tokens
    ) -> Again:
        if chat != self.chat or self.after is None:
            raise Fault(f"{KNOB}: nothing of {chat} is to be repeated")
        again = Again(chat, start, tokens, self.after)
        self._watch(output, start, tokens)
        return again

    def sent_plain(self, output: object, chat: str, start: int, tokens: Tokens) -> None:
        """A round of a chat that writes alone, sent the way every round is."""
        if self.rounds or self.after is not None:
            raise Fault(
                f"{KNOB}: a plain round of {chat} at {start} with "
                f"{len(self.rounds)} round(s) of {self.chat} in flight"
            )
        if chat != self.chat:
            self.chat, self.tally = chat, Tally()
        self._watch(output, start, tokens)

    def _watch(self, output: object, start: int, tokens: Tokens) -> None:
        self.rounds.append(_Round(output, start, tokens))
        # A plain round can ask for its successor's guesses even when
        # its own never left the card. Neither placeholders nor DEAD fly.
        self.source = (
            Source.NONE if -1 in tokens or DEAD in tokens else Source.NOT_ASKED
        )
        self.after = None

    # -- an answer
    def answered(self, output: object, written: Sequence[int]) -> Answer:
        """The answer of the step ``output``: the guesses it kept and its own token."""
        if not self.rounds or self.rounds[0].output is not output:
            return Plain()
        this = self.rounds.popleft()
        if this.void:
            self.tally.void += 1
            return Void()
        if not self.rounds:
            return Plain()
        behind = self.rounds[0]
        if tuple(written) == (*this.tokens[1:], behind.tokens[0]):
            self.tally.right += 1
            return AsCounted()
        for r in self.rounds:
            r.void = True
        self.after = this.start
        return Broken(len(self.rounds))

    # -- the chat ends or starts over
    def forget(self, chat: str) -> None:
        if chat != self.chat:
            return
        t = self.tally
        if t.early:
            self.log(
                f"{KNOB}: a chat ended: {t.early} rounds sent early in {t.flights} "
                f"flights, {t.right} of them counted on "
                f"the right text, {t.void} answers thrown away"
            )
        self.chat, self.after, self.source, self.tally = (
            None,
            None,
            Source.NOT_ASKED,
            Tally(),
        )
        self.rounds.clear()

    def in_flight(self, chat: str) -> bool:
        return chat == self.chat and bool(self.rounds)
