#!/usr/bin/env python3
"""Wait for each listed entry's scheduler manifest and every worker commit."""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.request import urlopen


@dataclass(frozen=True)
class Entry:
    entry: str
    prompt_tokens: int
    kind: Literal["pinned", "conversation", "mark"]


def listed_entries(rows: list[dict]) -> tuple[Entry, ...]:
    entries = []
    for row in rows:
        entry, prompt_tokens, kind = row["entry"], row["prompt_tokens"], row["kind"]
        if not re.fullmatch(r"[0-9a-f]{32}", entry):
            raise ValueError("invalid store entry ID")
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise ValueError("invalid entry prompt length")
        if kind not in ("pinned", "conversation", "mark"):
            raise ValueError("unknown entry kind")
        entries.append(Entry(entry, prompt_tokens, kind))
    if len({entry.entry for entry in entries}) != len(entries):
        raise ValueError("store listing repeats an entry ID")
    return tuple(sorted(entries, key=lambda row: row.entry))


def expected_workers(geometry: dict) -> set[str]:
    tp = geometry["tp"]
    stages = geometry["stages"]
    if type(tp) is not int or tp < 1 or not isinstance(stages, list) or not stages:
        raise ValueError("invalid record-set stage geometry")
    if geometry["per_card"] != "per_rank":
        raise ValueError("the manifest gate requires a per-rank record set")
    return {f"s{stage}r{rank}" for stage in range(len(stages)) for rank in range(tp)}


FOLDERS = {"pinned": "pinned", "conversation": "conversations"}


def committed(store: Path, entry: Entry, workers: set[str]) -> bool:
    paths = [store / folder / "entries" / f"{entry.entry}.json" for folder in FOLDERS.values()]
    files = [path for path in paths if path.is_file()]
    if not files:
        return False
    manifest, = files
    data = json.loads(manifest.read_bytes())
    for chunk in [*data["chunks"], data["head"]]:
        if not re.fullmatch("[a-f0-9]+", chunk["id"]):
            raise ValueError("Invalid chunk identifier")
        folder = store / FOLDERS[chunk["folder"]] / "chunks" / chunk["id"]
        if not all((folder / f"{worker}.json").is_file() for worker in workers):
            return False
    return True


def drain(url: str, root: Path, log: Path, writers: int) -> None:
    deadline = time.monotonic() + 600
    paths = set(re.findall(r"active \(scheduler\): record set (.+?) under root ", log.read_text()))
    active, = paths
    store = Path(active).resolve()
    if store.parent != root.resolve():
        raise ValueError("The server uses a different store")
    workers = expected_workers(json.loads((store / "SET.json").read_bytes())["geometry"])
    if len(workers) != writers:
        raise ValueError(f"Expected {writers} store writers")

    def listing() -> tuple[Entry, ...]:
        with urlopen(url + "/v41/store", timeout=10) as response:
            return listed_entries(json.load(response)["entries"])

    while time.monotonic() < deadline:
        with urlopen(url + "/metrics", timeout=10) as response:
            metrics = response.read().decode().splitlines()
        counts = [float(line.split()[-1]) for line in metrics
                  if re.match(r"vllm:num_requests_(running|waiting)[{ ]", line)]
        if len(counts) < 2:
            raise ValueError("INCONCLUSIVE: missing request counters")
        if not any(counts):
            rows = listing()
            if all(committed(store, row, workers) for row in rows) and listing() == rows:
                print(f"All {writers} workers committed the chunks of {len(rows)} entries")
                return
        time.sleep(1)
    raise SystemExit("INCONCLUSIVE: requests or saves still outstanding. Server left running.")


if __name__ == "__main__":
    drain(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
