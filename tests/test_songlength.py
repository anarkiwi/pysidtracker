"""Tests for HVSC song lengths as play calls."""

import pytest

from vagrant_moses import memmap as mm

from pysidtracker.songlength import (
    calls_per_second,
    read_songlengths,
    song_calls,
    song_calls_all,
)

from .helpers import build_prg
from .test_cadence import latch, psid

FOUR_A_FRAME = latch(mm.PAL.cycles_per_frame // 4 - 1)
SONG_CALLS = (
    ("pal-raster", psid(b""), 10, 502),
    ("ntsc-raster", psid(b"", flags=0b10 << 2), 10, 599),
    ("cia-driver-latch", psid(b"", speed=1), 10, 600),
    ("cia-init-4x", psid(FOUR_A_FRAME, speed=1), 10, 2005),
    ("ceil", psid(b"", songs=2), 235.594, 11810),
)


def test_song_calls_at_each_rate_source(
    one_engine, songlengths
):  # pylint: disable=unused-argument
    upper = "FEDCBA9876543210" * 2
    with songlengths.path.open("a", encoding="latin-1") as out:
        out.write(f"; /MUSICIANS/X/x.sid\n{upper}=0:05 1:02.5(G) 10:00.1234\n")
        out.write("not-an-entry=1:00\n" + "g" * 32 + "=1:00\n")
    for _, tune, seconds, _ in SONG_CALLS:
        songlengths.add(tune, seconds)
    lengths = read_songlengths(songlengths.path)
    assert lengths[upper.lower()] == [5.0, 62.5, 600.123]
    assert len(lengths) == len(SONG_CALLS) + 1
    got = {name: song_calls(tune, 1, lengths) for name, tune, _, _ in SONG_CALLS}
    assert got == {name: calls for name, _, _, calls in SONG_CALLS}
    tune = SONG_CALLS[-1][1]
    assert song_calls(tune, 2, lengths) is None
    assert song_calls(tune + b"\x00", 1, lengths) is None
    with pytest.raises(ValueError, match="1..2"):
        song_calls(tune, 3, lengths)
    assert song_calls_all(tune, lengths) == {1: 11810}
    assert song_calls_all(tune + b"\x00", lengths) is None
    pal = mm.PAL.clock_hz / mm.PAL.cycles_per_frame
    assert calls_per_second(psid(b"", songs=2, start_song=2)) == pytest.approx(pal)
    assert calls_per_second(build_prg(b"\x60", 0x1000)) == pytest.approx(pal)
