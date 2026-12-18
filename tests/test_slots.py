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


def test_three_slots_and_init_keeps_kind():
    data = jmps(0x1009, 0x100A, 0x100B) + bytes([0x60] * 3)
    img = add_slots(_image(0x1000, data, init=0x1000))
    assert img.entries == {0x1000: "init", 0x1003: "slot", 0x1006: "slot"}
    assert img.ports == {0x1000: 0x30, 0x1003: 0x37, 0x1006: 0x37}


def test_add_slots_returns_same_image():
    img = _image(0x1000, jmps(0x1000))
    assert add_slots(img) is img


def test_port_follows_driver_banking():
    img = add_slots(_image(0xE000, jmps(0xE000)))
    assert img.ports[0xE000] == psid_iomap(0xE000) == 0x35


@pytest.mark.parametrize(
    "data, want",
    [
        (bytes([0xEA]) + jmps(0x1000), []),
        (jmps(0x1000) + bytes([0xEA] * 3) + jmps(0x1000), [0x1000]),
        (jmps(0x1000, 0x4000), [0x1000]),
        (jmps(0x1000) + bytes([0x4C, 0x00]), [0x1000]),
    ],
    ids=["stub-first", "gap", "target-unloaded", "slot-cut-off"],
)
def test_run_ends(data, want):
    img = _image(0x1000, data)
    assert list(slot_entries(img.mem, 0x1000, img.loaded())) == want


def test_most_bounds_the_run():
    mem = np.zeros(0x10000, dtype=np.uint8)
    mem[0x1000 : 0x1000 + 60] = np.frombuffer(jmps(*[0x1000] * 20), dtype=np.uint8)
    assert len(slot_entries(mem, 0x1000)) == 16
    assert len(slot_entries(mem, 0x1000, most=2)) == 2


@pytest.mark.parametrize("load, want", [(0xFFFD, [0xFFFD]), (0xFFFE, []), (0xFFFF, [])])
def test_never_crosses_ffff(load, want):
    mem = np.zeros(0x10000, dtype=np.uint8)
    mem[0xFFFA:] = np.frombuffer(jmps(0xFFFA, 0xFFFA), dtype=np.uint8)
    mem[0x0000:3] = np.frombuffer(jmps(0x0000), dtype=np.uint8)
    assert list(slot_entries(mem, load)) == want


def test_slots_import_is_light():
    heavy = ("z3", "lark", "scipy", "networkx", "cloudchaymber", "dejennings")
    code = (
        "import sys, pysidtracker.slots; "
        f"print([m for m in {heavy!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_package_attributes_resolve_lazily():
    assert pysidtracker.slot_entries is slot_entries
    assert "SidImage" in dir(pysidtracker)
    with pytest.raises(AttributeError):
        getattr(pysidtracker, "no_such_name")
