"""Snapshot every disassembly-facing result of a set of tunes, to compare two builds.

``python tools/disasm_snapshot.py OUT.json TUNE.sid ...`` writes the snapshot;
``python tools/disasm_snapshot.py --diff OLD.json NEW.json`` prints each differing
(tune, result) and exits with their count.
"""

import argparse
import hashlib
import io
import json
import sys

from tqdm import tqdm

from pysidtracker import host_check, pathfuzz, paths
from pysidtracker.codescan import find_code_all, jump_table, play_entries
from pysidtracker.detect import resolve_entry_points
from pysidtracker.disasm import disassemble, entry_labels, image_after_init
from pysidtracker.image import SidImage
from pysidtracker.provenance import format_explain, trace_frames
from pysidtracker.relocate import walk_code
from pysidtracker.variants import build_signature
from pysidtracker.whydiff import cpu_history

FRAMES = 4
CALL_CYCLES = 300_000
HOST_CYCLES = (3_000_000, 3_020_000)
#: Generic code patterns scanned in every tune.
SCANS = (
    "20 {target:w}",
    "4C ?? ?? 4C {target:w}",
    "A9 {value} 8D {addr:w}",
    "BD {table:w} 9D ?? D4",
    "B9 ?? ?? 99 {sid:w}",
)


def _rows(rows):
    return [f"{a:04X} {raw.hex()} {text}" for a, raw, text in rows]


def _guard(out, name, fn):
    try:
        out[name] = fn()
    except Exception as exc:  # pylint: disable=broad-except
        out[name] = f"error: {type(exc).__name__}: {exc}"


def snapshot(path):
    """``{result: value}`` of the tune at ``path``."""
    with open(path, "rb") as f:
        data = f.read()
    out = {}
    image = SidImage.from_bytes(data)
    labels = entry_labels(image)
    _guard(out, "disasm", lambda: _rows(disassemble(image, labels=labels)))
    _guard(
        out,
        "disasm_init",
        lambda: _rows(
            disassemble(image_after_init(SidImage.from_bytes(data)), labels=labels)
        ),
    )

    def signature():
        sig = build_signature(data)
        return [list(sig.key), [str(i) for i in sig.insns]]

    _guard(out, "signature", signature)

    def walk():
        init, play = resolve_entry_points(image.header, image.load)
        code = walk_code(image, [init, play], image.load, image.end)
        return sorted(code.items())

    _guard(out, "walk_code", walk)

    def static():
        code = paths.static_code(data)
        return [
            sorted(code.edges),
            sorted(code.edge_names().values()),
            [code.text(pc) for pc in sorted(code.seen)],
            [list(code.insn(pc)[3]) for pc in sorted(code.seen)],
            sorted(code.pred.items()),
            sorted(code.calls.items()),
        ]

    _guard(out, "static_code", static)

    def scans():
        found = {
            spec: [
                [m.addr, sorted(m.captures.items())] for m in find_code_all(image, spec)
            ]
            for spec in SCANS
        }
        end = jump_table(image, image.end)
        found["jump_table"] = end
        found["play_entries"] = sorted(play_entries(image, end)) if end else None
        return found

    _guard(out, "codescan", scans)
    _guard(
        out,
        "data_mask",
        lambda: hashlib.sha1(pathfuzz.data_mask(data, 0, FRAMES).tobytes()).hexdigest(),
    )
    _guard(
        out,
        "explain",
        lambda: format_explain(
            trace_frames(
                SidImage.from_bytes(data),
                FRAMES,
                labels=labels,
                max_cycles=CALL_CYCLES,
            ),
            FRAMES - 1,
        ),
    )
    _guard(
        out,
        "cpu_history",
        lambda: [
            f"{s.pc:04X} {s.raw.hex()} {s.text}"
            for s in cpu_history(data, 1, max_cycles=CALL_CYCLES)
        ],
    )

    def host():
        buf = io.StringIO()
        host_check.trace(data, *HOST_CYCLES, out=buf)
        return buf.getvalue()

    _guard(out, "host_trace", host)
    return out


def diff(old, new):
    """Print each differing (tune, result); return their count."""
    bad = 0
    for tune in sorted(set(old) | set(new)):
        a, b = old.get(tune, {}), new.get(tune, {})
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                bad += 1
                print(f"{tune}: {key}")
    return bad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--diff", action="store_true")
    parser.add_argument("out")
    parser.add_argument("tunes", nargs="+")
    args = parser.parse_args(argv)
    if args.diff:
        with open(args.out, encoding="utf-8") as f_old:
            old = json.load(f_old)
        with open(args.tunes[0], encoding="utf-8") as f_new:
            return diff(old, json.load(f_new))
    result = {t: snapshot(t) for t in tqdm(args.tunes, unit="tune")}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
