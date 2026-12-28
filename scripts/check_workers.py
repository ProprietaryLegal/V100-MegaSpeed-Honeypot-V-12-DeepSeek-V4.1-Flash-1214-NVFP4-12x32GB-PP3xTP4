"""Verify the three-stage workers' startup and first-use messages, or a shutdown receipt."""
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

PREFIX = re.compile(r"\((?P<proc>[A-Za-z_][A-Za-z_0-9]*) pid=\d+\) ")
BAR = re.compile(r"\d+/\d+ \[\d+:\d+<[^\]]*\]")           # where a tqdm bar ends
LOGGER = re.compile(r"(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) \d\d-\d\d \d\d:\d\d:\d\d ")
WORKERS = tuple(f"Worker_PP{p}_TP{t}" for p in range(3) for t in range(4))


def own_lines(lines):
    """Each process's line by itself, without its newline. A line whose name was written before another's keeps it."""
    waiting = []                                          # names written, their text still to come
    for physical in lines:
        for part in re.split(r"[\r\n]+", physical):
            cuts = sorted({0, len(part)} | {m.end() for m in BAR.finditer(part)} | {m.start() for m in PREFIX.finditer(part)})
            for a, b in zip(cuts, cuts[1:]):
                line = part[a:b]
                name = PREFIX.match(line)
                if name and name.end() == len(line):
                    waiting.append(line)
                    continue
                if name:
                    waiting = [w for w in waiting if w != name[0]]
                elif BAR.search(line):
                    waiting = waiting[:-1]                # a bar without a name: the name before it was the bar's own
                    continue
                elif LOGGER.match(line) and len(set(waiting)) == 1:
                    line = waiting.pop() + line
                    waiting = []
                if line.strip():
                    yield line


def worker_of(line):
    name = PREFIX.match(line)
    return name["proc"] if name and name["proc"] in WORKERS else None


LAST = max(w.split("_")[1] for w in WORKERS)                                    # the stage that samples and drafts
EVERY, SAMPLES = WORKERS, tuple(w for w in WORKERS if LAST in w)
FIRST, NOT_FIRST = tuple(w for w in WORKERS if "PP0" in w), tuple(w for w in WORKERS if "PP0" not in w)


class Line(NamedTuple):
    text: str            # a pattern; {v} is the adopted value, {last} the last part of a path
    workers: tuple       # who must have written it


def prompt(name, *used):
    """A switch of the prompt's path: each worker names it while it builds the model."""
    return [Line(name + r"={v} active \(stage \d, TP rank \d\)", EVERY)], [Line(text, EVERY) for text in used]


SWITCHES = {   # name -> (the lines of a start, the lines of a first use)
    "VLLM_V41_ATTN_LANE": prompt("VLLM_V41_ATTN_LANE", r"VLLM_V41_ATTN_LANE={v} ran$"),
    "VLLM_V41_NORM_ONE": prompt("VLLM_V41_NORM_ONE", r"VLLM_V41_NORM_ONE=1 ran$"),
    "VLLM_V41_UNPACK16": prompt("VLLM_V41_UNPACK16", r"VLLM_V41_UNPACK16=1 active$"),
    "VLLM_V41_QKV_BLAS": prompt("VLLM_V41_QKV_BLAS"),
    "VLLM_V41_WO_A_BLAS": prompt("VLLM_V41_WO_A_BLAS"),
    "VLLM_V41_JOINED_BLAS": prompt("VLLM_V41_JOINED_BLAS"),
    "VLLM_V41_CUTLASS": prompt("VLLM_V41_CUTLASS", r"VLLM_V41_CUTLASS=1 active$"),
    "VLLM_V41_TURN_ROWS": prompt("VLLM_V41_TURN_ROWS"),
    "VLLM_V41_OWN_INPUTS": prompt("VLLM_V41_OWN_INPUTS"),
    "VLLM_V41_TURN_GATE": prompt("VLLM_V41_TURN_GATE"),
    "VLLM_V41_REWIND_AHEAD": prompt("VLLM_V41_REWIND_AHEAD"),
    "VLLM_V41_PP_EARLY": ([Line(r"VLLM_V41_PP_EARLY={v} active \(stage \d, TP rank \d\)", NOT_FIRST)], []),   # the board it leaves and the one it reaches
    "VLLM_V41_INPUTS_AHEAD": ([Line(r"VLLM_V41_INPUTS_AHEAD={v} active: ", FIRST)], []),
    "VLLM_V41_ROUND_AHEAD": ([Line(r"VLLM_V41_ROUND_AHEAD={v} active: ", FIRST)], [Line(r"VLLM_V41_ROUND_AHEAD: \d+ rounds ran before their step", FIRST)]),
    "VLLM_V41_COPY_AHEAD": ([Line(r"VLLM_V41_COPY_AHEAD active \(runner\): rounds the scheduler gives the tokens of; ", EVERY)], []),   # a copy is not in every chat: its rounds are counted when one ends
    "VLLM_V41_ANSWER_FIRST": ([Line(r"VLLM_V41_ANSWER_FIRST=1 active: ", SAMPLES)], []),
    "VLLM_V41_DRAFT_WINDOW_FIRST": ([], [Line(r"VLLM_V41_DRAFT_WINDOW_FIRST=1 active: a prompt's last \d+ rows", SAMPLES)]),
    "VLLM_V41_OPEN6": ([Line(r"VLLM_V41_OPEN6=1 captured on SM70: ", FIRST)], []),
    "VLLM_V41_TURN_ATTEND6": ([Line(r"VLLM_V41_TURN_ATTEND6=1 captured on SM70: ", EVERY)], []),
    "VLLM_V41_ACT6": ([Line(r"VLLM_V41_ACT6=1 captured on SM70: ", EVERY)], []),
    "VLLM_V41_CHOOSE6": ([Line(r"VLLM_V41_CHOOSE6=1 captured on SM70: ", EVERY)], []),
    "VLLM_V41_PLAN6": ([Line(r"VLLM_V41_PLAN6=1 captured on SM70: ", EVERY)], []),
    "VLLM_V41_LATE6": ([Line(rf"VLLM_V41_LATE6=1 captured on SM70: the half after the {half}, ", EVERY) for half in ("attention", "experts")], []),
    "VLLM_V41_SLOT_GRAPHS_SHARE": ([Line(r"VLLM_V41_SLOT_GRAPHS_SHARE=1 active: \d+ slots capture on one stream into one pool", EVERY)], []),
    "VLLM_V41_ACCEPT_TEMP": ([Line(r"VLLM_V41_ACCEPT_TEMP=1 active: ", SAMPLES)], []),
    "VLLM_V41_NON_BOS_GUARD": ([Line(r"VLLM_V41_NON_BOS_GUARD=1 active: ", EVERY)], []),
    "VLLM_V41_TWICE": ([Line(r"VLLM_V41_TWICE active: {last}, ", NOT_FIRST)], []),   # the boards that run layers again
    "VLLM_V41_TWICE6": ([Line(r"VLLM_V41_TWICE6=1 captured on SM70: ", NOT_FIRST)], []),
    "VLLM_V41_TWICE_MIX": ([Line(r"VLLM_V41_TWICE_MIX=1 captured on SM70: ", SAMPLES)], []),   # the exit rule is the last board's
}


SECOND = tuple(w for w in NOT_FIRST if w not in SAMPLES)
PIECES = {   # December 28
    "VLLM_V41_READ_HALF": ([Line(r"VLLM_V41_READ_HALF=1 active \(stage \d, TP rank \d\)", EVERY)], []),   # its "ran" comes with the first lone prompt of six whole chunks
    "VLLM_V41_LAST_ROWS": ([], [Line(r"VLLM_V41_LAST_ROWS ran: layers \d+-\d+, ", tuple(w for w in NOT_FIRST if w.endswith("TP0")))]),
    "VLLM_V41_FEW_ROWS": prompt("VLLM_V41_FEW_ROWS"),
    "VLLM_V41_ENGRAM_BESIDE": ([Line(r"VLLM_V41_ENGRAM_BESIDE ran: one block waits, layers 1 and 14", FIRST)], []),
    "VLLM_V41_NEAR6": ([Line(r"VLLM_V41_NEAR6 ran: six rows of window attention on X", FIRST)], []),
    "VLLM_V41_PP_INPUT_FIRST": ([Line(r"VLLM_V41_PP_INPUT_FIRST=1 active \(stage \d, TP rank \d, takes ", NOT_FIRST)],
                                [Line(r"VLLM_V41_PP_INPUT_FIRST ran: sent input then residual", SECOND), Line(r"VLLM_V41_PP_INPUT_FIRST ran: receiving six rows", SAMPLES)]),
    "VLLM_V41_INDEX_PLACE": ([Line(r"VLLM_V41_INDEX_PLACE=1 active \(rank \d\)", EVERY)], []),   # its "ran" comes with the first follow-up inside its measured lengths
    "VLLM_V41_DRAFT5": ([Line(r"VLLM_V41_DRAFT5=1 active: the drafter's round on v41draft5, rank \d", SAMPLES)],
                        [Line(r"VLLM_V41_DRAFT5 ran: three draft layers, head and five ", SAMPLES)]),
    "VLLM_V41_TAIL6": ([Line(r"VLLM_V41_TAIL6=1 active: a round's books, the drafter's keys from ", SAMPLES)], []),   # its "ran" comes with the first round nobody asks probabilities of
    "VLLM_V41_GUESS6": ([Line(r"VLLM_V41_GUESS6=1 active: norm, head and five guesses in two launches, ", SAMPLES)], []),   # DRAFT5's graph ends in them
    "VLLM_V41_NATIVE_PROMPT": ([], [Line(r"VLLM_V41_NATIVE_PROMPT ran: packed576, six routes on SM70", EVERY)]),
    "VLLM_V41_RINGS_BESIDE": ([], [Line(r"VLLM_V41_RINGS_BESIDE ran: \d+ rings per slot, \d+ pinned bytes", EVERY)]),
}


def twelve_lines(adopted: dict[str, str]) -> dict[str, tuple[list[Line], list[Line]]]:
    """A capture per worker. Layers 2, 8 and 14 own the compressed keys. The last stage alone drafts."""
    keys = tuple(worker for worker in EVERY if worker not in SAMPLES)
    router = "v41unit6" if "VLLM_V41_UNIT6" in adopted else "v41late6"
    rules = {}
    for short in ("ASK6", "KEYS6", "SEEK6", "BEST6", "UNIT6", "QUICK6", "LEAN6", "DOWN_Q5"):
        name = "VLLM_V41_" + short
        rules[name] = ([Line(name + "=1 captured on SM70: ", keys if short == "KEYS6" else EVERY)], [])
    # Only index sources without a compressor use HIGH_BESIDE. With the 14/14/12 cut
    # layer 24 belongs to the middle stage. Layers 28, 32 and 36 belong to PP2.
    middle = tuple(worker for worker in EVERY if "PP1" in worker)
    rules["VLLM_V41_HIGH_BESIDE"] = ([
        Line(f"VLLM_V41_HIGH_BESIDE=1 captured on SM70: layer {layer}'s queries beside its index search",
             middle if layer == 24 else SAMPLES)
        for layer in (24, 28, 32, 36)
    ], [])
    rules["VLLM_V41_DOWN_Q5"][0].append(Line(r"VLLM_V41_DOWN_Q5: \d+ layers, \d+ MiB on this card for \d+", EVERY))
    rules["VLLM_V41_EVICT6"] = ([
        Line(f"VLLM_V41_EVICT6=1 active: {library} reads its weights evict-first", workers)
        for library, workers in (("v41slimx", EVERY), ("v41act6", EVERY), (router, EVERY), ("v41dk23_ops", SAMPLES))
    ], [])
    rules["VLLM_V41_BLOCK_CHECK"] = ([Line(r"VLLM_V41_BLOCK_CHECK={v} active: a sampled round's five guesses judged together", SAMPLES)], [])
    rules["VLLM_V41_FORMS"] = ([Line(r"VLLM_V41_FORMS: [1-9]\d* forms, ", EVERY)], [])
    return rules


def judge(when, log_lines, adopted):
    """(verdict, sentences). Pure."""
    lines = [(worker_of(line), line) for line in own_lines(log_lines) if "VLLM_V41_" in line]
    found = lambda text: {w for w, line in lines if re.search(text, line)}  # noqa: E731 - None: a line without a worker's name
    bad, said, unknown = [], [], []
    for name, (start, use) in (SWITCHES | twelve_lines(adopted) | PIECES).items():
        if name not in adopted:
            if seen := found(re.escape(name) + r"(?:=\S+)? (?:active|captured|ran)\b"):
                bad.append(f"{name} is not adopted and {len(seen)} workers say it is on")
            continue
        for line in [*start, *(use if when == "read" else ())]:
            text = line.text.replace("{v}", re.escape(adopted[name])).replace("{last}", re.escape(Path(adopted[name]).name))
            seen = found(text)
            missing = [w for w in line.workers if w not in seen]
            if missing and None in seen:
                unknown.append(f"{name}: {len(missing)} workers without /{text}/, and such a line without a worker's name")
            elif missing:
                bad.append(f"{name}: /{text}/ from {len(line.workers) - len(missing)} of {len(line.workers)} workers, missing {' '.join(missing[:4])}")
            else:
                said.append(f"{name}={adopted[name]}: {len(line.workers)} of {len(line.workers)} workers {'at the start' if line in start else 'at its first use'}")
    for name in ("VLLM_V41_COPY_AHEAD", "VLLM_V41_READ_HALF"):   # the scheduler decides, so it must say it too
        if name in adopted:
            times = sum(f"{name}={adopted[name]} active (scheduler)" in line for _, line in lines)
            (said if times == 1 else bad).append(f"{name}={adopted[name]}: {times} lines of the scheduler at the start, one expected")
    if bad:
        return 1, bad + unknown
    return (2, unknown) if unknown else (0, said or ["no switch in the table is adopted and none is on"])


def judge_stop(log_lines: Iterable[str]) -> tuple[int, list[str]]:
    """An empty device alone cannot establish that the worker queues drained."""
    saved = re.compile(
        r"\(EngineCore pid=\d+\) INFO \d\d-\d\d \d\d:\d\d:\d\d \[multiproc_executor.py:\d+\] "
        r"Stop: the cards have finished, the workers' \d+ waiting saves are on the disk \(\d+\.\d+ s\)\."
    )
    receipts = 0
    for line in own_lines(log_lines):
        if ("Stop: of the workers'" in line or "A worker did not finish" in line
                or "a save's write ended in an error" in line):
            return 1, ["The server reports an incomplete stop or a failed save. Inspect the server log."]
        if saved.fullmatch(line.rstrip()):
            receipts += 1
    if receipts != 1:
        return 2, [f"Expected one executor receipt for waiting saves, found {receipts}."]
    return 0, ["The executor finished all waiting saves."]



if __name__ == "__main__":
    phase, filename, *args = sys.argv[1:]
    with Path(filename).open(encoding="utf-8", newline="\n") as log:
        if phase == "stop":
            status, messages = judge_stop(log)
        elif phase in ("boot", "read"):
            pid, settings = args
            env = dict(pair.split(b"=", 1) for pair in Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0") if pair)
            expected = dict(line.split("=", 1) for line in Path(settings).read_text().splitlines() if line.startswith("VLLM_"))
            for key, value in expected.items():
                if env.get(key.encode()) != value.encode():
                    sys.exit(f"Server setting mismatch for {key}")
            status, messages = judge(phase, log, {k: v for k, v in expected.items() if v != "0"})
        else:
            sys.exit("Expected boot, read or stop")
    if status:
        sys.exit(("FAIL" if status == 1 else "INCONCLUSIVE") + "\n" + "\n".join(messages))
    print(f"Verified {phase} log ({len(messages)} checks)")
