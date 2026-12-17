"""Tests for the audio device-resolution and timing helpers."""

import pytest

from vagrant_moses import memmap as mm
from pysidtracker import (
    frames_to_seconds,
    resolve_device,
    seconds_to_frames,
)


class _FakeSID:
    sampling_hz = 44100


def test_resolve_device_bad_model():
    with pytest.raises(ValueError, match="chip model"):
        resolve_device(_FakeSID(), model="9999")


def test_frames_to_seconds_round_trip():
    seconds = frames_to_seconds(50, mm.PAL.cycles_per_frame, mm.PAL.clock_hz)
    assert seconds_to_frames(seconds, mm.PAL.cycles_per_frame, mm.PAL.clock_hz) == 50
