"""HVSC documented song lengths as play calls.

:func:`read_songlengths` reads ``Songlengths.md5``, :func:`calls_per_second` is a
song's play rate as its player really runs, and :func:`song_calls` joins the two.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional

from .cadence import cadence_from_latch, playroutine_cadence
from .image import SidImage
from .source import read_bytes

SONGLENGTHS = "DOCUMENTS/Songlengths.md5"
_TIME = re.compile(r"(\d+):(\d+)(?:\.(\d+))?")


def read_songlengths(path) -> Dict[str, List[float]]:
    """``md5 -> [seconds per song]`` from the HVSC ``Songlengths.md5`` at ``path``.

    Keys are the lower-case hex MD5 of the whole ``.sid`` file; times are ``m:ss``
    with optional fractional seconds, any ``(G)``-style attribute ignored.
    """
    out = {}
    for line in Path(path).read_text("latin-1").splitlines():
        md5, sep, lens = line.partition("=")
        if sep and len(md5) == 32:
            out[md5.lower()] = [
                int(m) * 60 + int(s) + int((ms or "0").ljust(3, "0")[:3]) / 1000
                for m, s, ms in _TIME.findall(lens)
            ]
    return out


def calls_per_second(tune, song: Optional[int] = None) -> float:
    """Play calls a second of 1-based ``song`` (default the header's start song) of
    ``tune`` (a path or bytes), per :func:`~pysidtracker.cadence.playroutine_cadence`.

    See ``docs/cadence.md`` for what the header decides and what running init does;
    a headerless image plays once a PAL frame.
    """
    image = SidImage.from_bytes(read_bytes(tune))
    if image.header is None:
        return cadence_from_latch(None).calls_per_second
    song = image.header.start_song if song is None else song
    return playroutine_cadence(image, subtune=max(song, 1) - 1).calls_per_second


def song_calls(tune, song: int, lengths: Mapping[str, List[float]]) -> Optional[int]:
    """Play calls in the documented length of 1-based ``song`` of ``tune`` (a path or
    bytes): ``ceil(seconds * calls_per_second)``.

    ``lengths`` is :func:`read_songlengths`'s table; ``None`` when it does not list
    the file's MD5 or lists no time for ``song``.
    """
    data = read_bytes(tune)
    listed = lengths.get(hashlib.md5(data).hexdigest(), ())
    if not 0 < song <= len(listed):
        return None
    return math.ceil(round(listed[song - 1] * calls_per_second(data, song), 6))
