"""Tests for HVSC song lengths as play calls."""

import hashlib

import pytest

from vagrant_moses import memmap as mm

from pysidtracker.songlength import calls_per_second, read_songlengths, song_calls

from .helpers import build_prg
from .test_cadence import latch, psid

FOUR_A_FRAME = latch(mm.PAL.cycles_per_frame // 4 - 1)


def test_read_songlengths(one_engine, tmp_path):  # pylint: disable=unused-argument
    md5a, md5b = "0123456789abcdef" * 2, "FEDCBA9876543210" * 2
    path = tmp_path / "Songlengths.md5"
    path.write_text(
        "[Database]\n; /MUSICIANS/X/x.sid\n"
        f"{md5a}=0:05 1:02.5(G) 10:00.1234\n{md5b}=0:30.25\nnot-an-entry=1:00\n",
        "latin-1",
    )
    assert read_songlengths(path) == {
        md5a: [5.0, 62.5, 600.123],
        md5b.lower(): [30.25],
    }


@pytest.mark.parametrize(
    "tune,seconds,calls",
    [
        (psid(b""), 10, 502),
        (psid(b"", flags=0b10 << 2), 10, 599),
        (psid(b"", speed=1), 10, 600),
        (psid(FOUR_A_FRAME, speed=1), 10, 2005),
        (psid(b""), 235.594, 11810),
    ],
    ids=["pal-raster", "ntsc-raster", "cia-driver-latch", "cia-init-4x", "ceil"],
)
def test_song_calls_at_each_rate_source(
    one_engine, songlengths, tune, seconds, calls
):  # pylint: disable=unused-argument
    songlengths.add(tune, seconds)
    lengths = read_songlengths(songlengths.path)
    assert song_calls(tune, 1, lengths) == calls
    assert song_calls(tune, 2, lengths) is None
    assert song_calls(tune + b"\x00", 1, lengths) is None
    assert hashlib.md5(tune).hexdigest() in lengths


def test_calls_per_second_defaults(one_engine):  # pylint: disable=unused-argument
    pal = mm.PAL.clock_hz / mm.PAL.cycles_per_frame
    assert calls_per_second(psid(b"", songs=2, start_song=2)) == pytest.approx(pal)
    assert calls_per_second(build_prg(b"\x60", 0x1000)) == pytest.approx(pal)
