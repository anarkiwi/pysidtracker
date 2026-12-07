"""Tests for the jennings init/timer-vector tracer."""

import pytest

from pysidtracker import InitTrace, SidImage, SidParseError, trace_init

from .helpers import build_prg, build_psid, lda_sta

jennings = pytest.importorskip("jennings")


def _init_code():
    """Init that latches the CIA timer, installs an IRQ vector, sets raster, RTS."""
    return (
        lda_sta(0x24, 0xDC04)  # Timer-A lo latch
        + lda_sta(0x40, 0xDC05)  # Timer-A hi latch
        + lda_sta(0x00, 0x0314)  # IRQ vector lo
        + lda_sta(0x20, 0x0315)  # IRQ vector hi
        + lda_sta(0x37, 0xD012)  # raster compare
        + bytes([0x60])  # RTS
    )


def test_trace_captures_latch_vector_and_raster():
    data = build_psid(_init_code(), load=0x1000, init=0x1000, play=0x1000)
    trace = trace_init(SidImage.from_bytes(data))
    assert isinstance(trace, InitTrace)
    assert trace.cia1_timer_latch == 0x4024
    assert trace.cia2_timer_latch is None
    assert trace.irq_vector == 0x2000
    assert trace.nmi_vector is None
    assert trace.vic_raster == 0x37
    assert 0xDC04 in trace.registers_touched
    assert 0x0314 in trace.registers_touched


def test_trace_play_calls_and_sid_writes():
    # init RTS immediately; play writes a SID register each call.
    init = bytes([0x60])
    play = lda_sta(0x0F, 0xD418) + bytes([0x60])
    code = init + play
    data = build_psid(code, load=0x1000, init=0x1000, play=0x1001)
    trace = trace_init(SidImage.from_bytes(data), play_calls=2)
    assert trace.sid_writes.get(0xD418) == 0x0F
    assert trace.cia1_timer_latch is None


def test_trace_requires_header():
    img = SidImage.from_bytes(build_prg(bytes([0x60]), load=0x1000))
    with pytest.raises(SidParseError):
        trace_init(img)
