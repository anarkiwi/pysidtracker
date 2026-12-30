"""Tests for the ``JMP abs`` slot table entries at a player's load address."""

import subprocess
import sys

import numpy as np
import pytest
from dejennings import Image
from vagrant_moses.c64 import psid_iomap

import pysidtracker
from pysidtracker.slots import add_slots, slot_entries

from .helpers import jmps


def _image(load, data, init=None):
    img = Image().place(load, data)
    img.header = {"load": load}
    if init is not None:
        img.entry(init, "init", 0x30)
    return img


def _top(load, data):
    mem = np.zeros(0x10000, dtype=np.uint8)
    mem[load : load + len(data)] = np.frombuffer(data, dtype=np.uint8)
    return mem


@pytest.mark.usefixtures("one_engine")
def test_slot_entries_where_the_run_ends():
    loaded = [
        ("stub-first", bytes([0xEA]) + jmps(0x1000), []),
        ("gap", jmps(0x1000) + bytes([0xEA] * 3) + jmps(0x1000), [0x1000]),
        ("target-unloaded", jmps(0x1000, 0x4000), [0x1000]),
        ("slot-cut-off", jmps(0x1000) + bytes([0x4C, 0x00]), [0x1000]),
    ]
    for name, data, want in loaded:
        img = _image(0x1000, data)
        assert list(slot_entries(img.mem, 0x1000, img.loaded())) == want, name
    run = _top(0x1000, jmps(*[0x1000] * 20))
    assert len(slot_entries(run, 0x1000)) == 16
    assert len(slot_entries(run, 0x1000, most=2)) == 2
    top = _top(0xFFFA, jmps(0xFFFA, 0xFFFA))
    top[0:3] = np.frombuffer(jmps(0x0000), dtype=np.uint8)
    for load, want in ((0xFFFD, [0xFFFD]), (0xFFFE, []), (0xFFFF, [])):
        assert list(slot_entries(top, load)) == want, hex(load)


@pytest.mark.usefixtures("one_engine")
def test_add_slots_keeps_kinds_and_banks():
    data = jmps(0x1009, 0x100A, 0x100B) + bytes([0x60] * 3)
    img = _image(0x1000, data, init=0x1000)
    assert add_slots(img) is img
    assert img.entries == {0x1000: "init", 0x1003: "slot", 0x1006: "slot"}
    assert img.ports == {0x1000: 0x30, 0x1003: 0x37, 0x1006: 0x37}
    high = add_slots(_image(0xE000, jmps(0xE000)))
    assert high.ports[0xE000] == psid_iomap(0xE000) == 0x35
    rsid = _image(0xE000, jmps(0xE000))
    rsid.kind = "rsid"
    assert add_slots(rsid).ports[0xE000] == 0x37
    assert add_slots(_image(0xE000, jmps(0xE000)), port=0x34).ports[0xE000] == 0x34


@pytest.mark.usefixtures("one_engine")
@pytest.mark.strain_exempt(
    kind="value",
    reason="asserts heavy modules are absent from a fresh interpreter's imports",
)
def test_slots_import_is_light():
    heavy = ("z3", "lark", "scipy", "networkx", "deity_informant_6502", "dejennings")
    code = (
        "import sys, pysidtracker.slots; "
        f"print([m for m in {heavy!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


@pytest.mark.usefixtures("one_engine")
def test_package_attributes_resolve_lazily():
    assert pysidtracker.slot_entries is slot_entries
    assert "SidImage" in dir(pysidtracker)
    with pytest.raises(AttributeError):
        getattr(pysidtracker, "no_such_name")
