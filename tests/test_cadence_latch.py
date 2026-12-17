"""Tests for the static-latch cadence path."""

import pytest

from vagrant_moses import memmap as mm
from pysidtracker import cadence_from_latch
from pysidtracker.cadence import TriggerSource


def test_cia_latch():
    cad = cadence_from_latch(0x5BF9)
    assert cad.cycles_per_call == 0x5BF9 + 1
    assert cad.source is TriggerSource.CIA_TIMER
    assert cad.latch == 0x5BF9
    assert cad.clock_hz == mm.PAL.clock_hz


def test_bad_clock():
    with pytest.raises(ValueError):
        cadence_from_latch(1000, "SECAM")
