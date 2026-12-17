"""The PSID/RSID boot RAM (pysidtracker.psid) against irqhost's sidplayfp boot.

irqhost boots a tune under its own build of sidplayfp's driver; outside that driver's page,
the vectors the two drivers point into their own code and the CPU port, each image here
must equal the RAM it boots, byte for byte.
"""

from __future__ import annotations

import random

import pytest
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU
from vagrant_moses import c64, roms
from vagrant_moses import memmap as mm
from vagrant_moses.machine import Machine

from pysidtracker import irqhost, psid
from pysidtracker.cadence import _driver_base
from pysidtracker.header import write_psid
from pysidtracker.image import SidImage

pytestmark = pytest.mark.usefixtures("one_engine")

SENTINEL = 0xCFF0
#: A booted-KERNAL stand-in: runs across zero page, the stack, the vectors and a tune.
RUNS = [(0x0002, b"\x11\x22\x33"), (0x0100, bytes(range(64))), (0x0300, b"\xa5" * 0x60)]
RUNS += [(0x1010, b"\x5a\x5b"), (0xA000, b"\xee" * 16)]


def _image(seed):
    return bytes(random.Random(seed).randbytes(0x10000))


@pytest.fixture(name="booted")
def _booted(monkeypatch):
    monkeypatch.setattr(psid, "poweron_writes", lambda: RUNS)


CASES = [
    ("PSID", 0x1000, 0x1060, 0x1000, 1, False),
    ("PSID", 0x1000, 0x1060, 0x1003, 2, True),
    ("PSID", 0xFFF0, 0x10000, 0xFFF0, 3, True),
    ("PSID", 0x0200, 0x0400, 0x0300, 1, False),
    ("PSID", 0xCF00, 0xD000, 0xCF10, 4, False),
    ("PSID", 0x0002, 0x00C0, 0x0010, 1, True),
    ("RSID", 0x0801, 0x0900, 0x080D, 1, False),
    ("RSID", 0x1000, 0x2000, 0x1000, 5, True),
    ("RSID", 0x0300, 0x0320, 0x0300, 1, False),
    ("BASIC", 0x0801, 0x0880, 0, 1, False),
    ("BASIC", 0x0801, 0x1000, 0, 7, True),
]
#: The KERNAL vectors (CINV, CBINV, NMINV) each kind's boot points, none for BASIC.
VECTORS = {
    "PSID": (psid.PSID_IRQ_EXIT, psid.PSID_JAM, psid.PSID_JAM),
    "RSID": (psid.PSID_IRQ_EXIT,),
    "BASIC": (),
}


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _sidplayfp(kind, load, end, init, song, ntsc, image):
    """``(ram, skip)``: pysidtracker's boot of the tune ``image[load:end]`` over ``image``,
    and the addresses its driver owns: its page, the vectors into it and the CPU port.
    """
    flags = (0x08 if ntsc else 0x04) | (0x02 if kind == "BASIC" else 0)
    data = write_psid(
        kind="PSID" if kind == "PSID" else "RSID",
        load=load,
        init=init,
        play=0,
        image=image[load:end],
        songs=song,
        flags=flags,
    )
    tune = SidImage.from_sid(data)
    m = Machine(ntsc=ntsc, backend="python")
    m.ram[:] = image
    irqhost._boot(m, tune, song - 1, None, RUNS)  # pylint: disable=protected-access
    base = _driver_base(tune)
    code, _ = Assembler(MPU()).assemble_program(
        irqhost._DRIVER, base
    )  # pylint: disable=W0212
    skip = set(range(base, base + len(code))) | set(range(mm.RAM_IRQ_VECTOR_LO, 0x031A))
    skip |= {0x0328, 0x0329, mm.CPU_DDR, mm.CPU_PORT}
    return bytes(m.ram), skip


@pytest.mark.usefixtures("booted")
def test_boot_image_is_sidplayfps_ram():
    for seed, case in enumerate(CASES):
        _check_boot(seed, *case)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _check_boot(seed, kind, load, end, init, song, ntsc):
    """The boot RAM of one case against sidplayfp's, and the KERNAL vectors it points."""
    image = _image(seed)
    got = psid.psid_boot_image(kind, load, end, init, ntsc, image)
    assert isinstance(got, bytearray)
    want, skip = _sidplayfp(kind, load, end, init, song, ntsc, image)
    assert [a for a in range(0x10000) if got[a] != want[a] and a not in skip] == []
    vectors = range(mm.RAM_IRQ_VECTOR_LO, 0x031A)
    if load < vectors.stop and end > vectors.start:
        assert got[load:end] == image[load:end]
        return
    under = bytearray(image)
    under[:0x3FF] = bytes(0x3FF)
    for addr, data in RUNS if kind != "PSID" else ():
        under[addr : addr + len(data)] = data
    want = b"".join(v.to_bytes(2, "little") for v in VECTORS[kind])
    assert (
        got[vectors.start : vectors.stop]
        == want + under[vectors.start + len(want) : 0x031A]
    )


@pytest.mark.usefixtures("booted")
def test_boot_image_puts_the_driver_tail_last():
    image = _image(99)
    bare = psid.psid_boot_image("PSID", 0x1000, 0x1100, 0x1000, image=image)
    got = psid.psid_boot_image(
        "PSID", 0x1000, 0x1100, 0x1000, image=image, sentinel=SENTINEL
    )
    code, ret = psid.psid_driver_tail("PSID", 0x1000, SENTINEL)
    assert got[SENTINEL - len(code) : SENTINEL] == code
    assert (
        bare[SENTINEL - len(code) : SENTINEL] == image[SENTINEL - len(code) : SENTINEL]
    )
    got[SENTINEL - len(code) : SENTINEL] = bare[SENTINEL - len(code) : SENTINEL]
    assert got == bare and ret == SENTINEL - 11


def test_driver_tails_enter_and_return_as_the_driver():
    code, ret = psid.psid_driver_tail("PSID", 0x1234, SENTINEL)
    assert code[:3] == bytes.fromhex("784c34") and code[3] == 0x12 and len(code) == 15
    assert ret == SENTINEL - 11 and code[-1] == 0x58
    code, ret = psid.psid_driver_tail("RSID", 0x1234, SENTINEL)
    assert code == bytes([0xAD, 0xEF, 0xCF, 0xF0, 0x00]) and ret == SENTINEL - 5


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="MUS"):
        psid.psid_boot_image("MUS", 0x1000, 0x1010, 0x1000)
    with pytest.raises(ValueError):
        psid.psid_driver_tail("psid", 0x1000, SENTINEL)


def test_rsid_offline_raises(monkeypatch):
    monkeypatch.setattr(psid, "poweron_writes", lambda: None)
    with pytest.raises(roms.RomFetchError):
        psid.psid_boot_image("RSID", 0x1000, 0x1010, 0x1000)
    assert psid.psid_boot_image("PSID", 0x1000, 0x1010, 0x1000)[mm.PALNTS] == 1
    got = psid.psid_boot_image("PSID", 0x1000, 0x1000, 0x1000, ntsc=True)
    ram = c64.poweron_ram()
    assert got[:0x3FF] != ram[:0x3FF]
    assert got[0x0400:] == ram[0x0400:]
    assert got[mm.PALNTS] == 0
    assert c64.read_vector(got, c64.NMI_VEC[0]) == psid.PSID_JAM
    assert [
        c64.read_vector(got, a) for a in (mm.VARTAB, mm.ARYTAB, mm.STREND, mm.EAL)
    ] == [0x1000] * 4


@pytest.mark.roms
@pytest.mark.parametrize("kind", ["RSID", "BASIC"])
@pytest.mark.usefixtures("real")
def test_rsid_boot_on_the_real_kernal_ram(kind):
    image = _image(7)
    runs = roms.poweron_writes()
    got = psid.psid_boot_image(kind, 0x0801, 0x0A00, 0x0801, True, image)
    for addr, data in runs:
        lo, hi = max(addr, 0x0400), min(addr + len(data), 0x0801)
        if lo < hi:
            assert got[lo:hi] == data[lo - addr : hi - addr]
    assert got[0x0801:0x0A00] == image[0x0801:0x0A00]
