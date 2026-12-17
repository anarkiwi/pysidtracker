"""Round trip a seeded HVSC sample through dejennings: per tune, descent from the entries
:func:`pysidtracker.dis_cli.sid_image` gives and a linear sweep of the load span, each rendered as
ACME source and reassembled by jennings to the same bytes (docs/hvsc-roundtrip.md)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import signal
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

# pylint: disable=wrong-import-position
import dejennings as dj

from pysidtracker.dis_cli import sid_image

DEFAULT_HVSC = "/scratch/datasets/hvsc"
LIMIT = 120


class Slow(Exception):
    """The tune ran past the per-tune limit."""


def _alarm(signum, frame):
    raise Slow()


def tunes(root):
    """Every ``.sid`` under ``root``, sorted."""
    out = []
    for d, _, files in os.walk(root):
        out += [os.path.join(d, f) for f in files if f.lower().endswith(".sid")]
    return sorted(out)


def sample(paths, root, n, seed):
    """``n`` of ``paths`` drawn by ``seed``, stratified by top-level HVSC directory."""
    groups = collections.defaultdict(list)
    for p in paths:
        groups[Path(p).relative_to(root).parts[:2]].append(p)
    rng = random.Random(seed)
    total, out = len(paths), []
    for key in sorted(groups):
        take = max(1, round(n * len(groups[key]) / total))
        out += rng.sample(groups[key], min(take, len(groups[key])))
    rng.shuffle(out)
    return sorted(out[:n])


def _cause(e):
    if isinstance(e, Slow):
        return "slow"
    if isinstance(e, dj.RoundTripError):
        return "roundtrip"
    if isinstance(e, dj.LoadError):
        return "load"
    return "%s in %s" % (
        type(e).__name__,
        traceback.extract_tb(e.__traceback__)[-1].name,
    )


def one(path):
    """The record of one tune."""
    rec = {"path": path}
    signal.signal(signal.SIGALRM, _alarm)
    for name, run in (("descend", dj.descend), ("linear", dj.linear)):
        t = time.monotonic()
        signal.alarm(LIMIT)
        try:
            img = sid_image(Path(path).read_bytes())
            lst = run(img)
            dj.roundtrip(lst)
            rec[name] = "ok"
            rec[name + "_insns"] = len(lst.insns)
            if name == "descend":
                rec["unresolved"] = len(lst.unresolved)
                rec["unreachable"] = len(lst.unreachable)
                rec["overlaps"] = len(lst.overlaps)
                rec["vectors"] = len(lst.vectors)
        except Exception as e:  # pylint: disable=broad-exception-caught
            rec[name] = _cause(e)
            rec[name + "_error"] = str(e)[:200]
        finally:
            signal.alarm(0)
        rec[name + "_s"] = round(time.monotonic() - t, 3)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("--hvsc", default=DEFAULT_HVSC)
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-j", "--jobs", type=int, default=2)
    ap.add_argument("--out", default="out/hvsc")
    args = ap.parse_args(argv)
    root = Path(args.hvsc) / "C64Music"
    if not root.is_dir():
        print("no HVSC at %s" % root, file=sys.stderr)
        return 1
    picked = sample(tunes(root), root, args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / ("seed%d-n%d.jsonl" % (args.seed, args.n))
    recs = []
    with Pool(args.jobs) as pool, open(dest, "w", encoding="utf-8") as f:
        for rec in tqdm(
            pool.imap_unordered(one, picked), total=len(picked), desc="hvsc"
        ):
            rec["path"] = str(Path(rec["path"]).relative_to(root))
            f.write(json.dumps(rec) + "\n")
            recs.append(rec)
    for name in ("descend", "linear"):
        ok = sum(r[name] == "ok" for r in recs)
        causes = collections.Counter(r[name] for r in recs if r[name] != "ok")
        secs = sorted(r[name + "_s"] for r in recs)
        print(
            "%-8s %d/%d ok (%.1f%%)  median %.2fs  max %.2fs  failures %s"
            % (
                name,
                ok,
                len(recs),
                100 * ok / max(1, len(recs)),
                secs[len(secs) // 2],
                secs[-1],
                dict(causes) or "none",
            )
        )
    print("records: %s" % dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
