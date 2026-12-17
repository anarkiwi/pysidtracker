#!/usr/bin/env python3
"""The driver's entry registers of each PSID's first song, checked constant over its calls.

``entry_regs_survey.py LIST OUT [--calls N] [--jobs N]``: ``LIST`` holds a PSID path per line
(a TSV's first column); each record gives the registers, or why they could not be proved
constant, and whether the driver's page changed over the calls.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Sequence

from pysidtracker import psid as P
from pysidtracker.image import SidImage


def check(path: str, calls: int) -> dict:
    """One song's record: ``regs`` or ``error``, and ``page_changed``."""
    rec: dict = {"path": path}
    try:
        data = Path(path).read_bytes()
        image = SidImage.from_bytes(data)
        span, free = P.driver_span(image), P.driver_free(image)
        regs, machine = P.entry_run(image, 0, calls)
        _, first = P.entry_run(image, 0, 1)
        page = slice(span.start, free.stop)
        rec["page_changed"] = bytes(machine.ram[page]) != bytes(first.ram[page])
        rec["free"] = len(free)
        rec["calls"] = len(regs)
        distinct = sorted(set(regs))
        rec["distinct"], rec["regs"] = len(distinct), distinct[:8]
        if len(regs) < calls:
            rec["error"] = f"entered play {len(regs)} times"
        elif len(distinct) > 1:
            rec["error"] = "registers vary"
    except Exception as exc:  # pylint: disable=broad-exception-caught
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("list", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--calls", type=int, default=P.ENTRY_CALLS)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    paths = [line.split("\t")[0] for line in args.list.read_text().splitlines() if line]
    tally: collections.Counter = collections.Counter()
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        open(args.out, "w", encoding="utf-8") as out,
    ):
        futures = [pool.submit(check, p, args.calls) for p in paths]
        for fut in tqdm(as_completed(futures), total=len(futures), unit="song"):
            rec = fut.result()
            out.write(json.dumps(rec) + "\n")
            out.flush()
            tally[rec.get("error", "constant").split(":")[0]] += 1
            tally["page changed"] += rec.get("page_changed", False)
    for key, n in tally.most_common():
        print(n, key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
