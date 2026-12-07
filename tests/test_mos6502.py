import pytest

"""Tests for the shared MOS 6502 primitives."""

from pysidtracker import OP_LEN, SidWriteCapturingMemory
from pysidtracker import mos6502


@pytest.mark.strain_exempt(reason="exercises code outside the measured package")
def test_op_len_table():
    assert len(OP_LEN) == 256
    assert set(OP_LEN) == {1, 2, 3}
    # Known lengths.
    assert OP_LEN[0xA9] == 2  # LDA #imm
    assert OP_LEN[0x8D] == 3  # STA abs
    assert OP_LEN[0x60] == 1  # RTS
    assert OP_LEN[0x4C] == 3  # JMP abs
    assert OP_LEN[0xEA] == 1  # NOP


def test_opcode_classes():
    assert mos6502.is_branch(0xD0)
    assert not mos6502.is_branch(0xEA)
    assert mos6502.is_inert(0xA9)
    assert mos6502.is_abs_store(0x8D)
    assert mos6502.is_zp_store(0x85)
    assert not mos6502.is_zp_store(0x8D)
    assert mos6502.disasm_len(0x8D) == 3
    assert mos6502.disasm_len(0x100) is None


def test_sid_write_capturing_memory():
    mem = SidWriteCapturingMemory(b"\xa9\x01", 0x1000)
    assert mem.r(0x1000) == 0xA9
    mem.w(0xD405, 0x11)
    mem.w(0x2000, 0x22)  # not a SID write
    mem.w(0xD418, 0x0F)
    assert mem.take() == [(5, 0x11), (0x18, 0x0F)]
    assert mem.take() == []  # cleared


class _Img:
    def __init__(self, data):
        self.mem = bytearray(0x10000)
        for addr, blob in data.items():
            self.mem[addr : addr + len(blob)] = blob

    def peek(self, addr):
        return self.mem[addr] if 0 <= addr < 0x10000 else 0


def test_walk_calls():
    img = _Img(
        {
            0x1000: b"\xea\x20\x00\x20\x60",  # NOP; JSR $2000; RTS
            0x2000: b"\x4c\x00\x30",  # JMP $3000
            0x3000: b"\x60",
            0x4000: b"\x60\x4c\x00\x40",  # RTS ends the walk
        }
    )
    assert mos6502.walk_calls(img, 0x1000, {0x3000}) == 0x3000
    assert mos6502.walk_calls(img, 0x1000, {0x5000}) is None
    assert mos6502.walk_calls(img, 0x4000, {0x4001}) is None
    img = _Img({0x1000: b"\x4c\x00\x10"})
    assert mos6502.walk_calls(img, 0x1000, {0x9999}) is None


def test_track_x_and_called_x_values():
    img = _Img(
        {
            0x1000: b"\xa2\x01\xe8\x4c\x00\x20",  # LDX #1; INX; JMP out
            0x2000: b"\x60",
            0x3000: b"\x20\x00\x20\xe8\x20\x00\x20\x4c\x00\x20",
            0x4000: b"\xea",
        }
    )
    assert mos6502.track_x(img, 0x1000, 0, 0x2000) == (2, True)
    assert mos6502.track_x(img, 0x4000, 0, 0x2000) == (0, False)
    assert mos6502.called_x_values(img, 0x3000, 0x2000) == (0, 1, 1)
    assert mos6502.called_x_values(img, 0x4000, 0x2000) == ()
