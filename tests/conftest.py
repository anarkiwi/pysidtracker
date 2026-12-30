"""Shared test configuration."""

import hashlib
import os
import socket
from urllib.parse import urlparse

import pytest
from vagrant_moses import roms

from pysidtracker import emu
from pysidtracker.songlength import SONGLENGTHS

pytest_plugins = ["pytester"]


def pytest_configure(config):
    """Leave the pysayme gate out of ``--strain`` runs: it covers no package code,
    so the strainer would count it as a redundant test."""
    if config.getoption("strain", False):
        config.option.pysayme = False


class Songlengths:
    """A synthetic HVSC ``Songlengths.md5`` under ``root``, the ``$HVSC`` tree."""

    def __init__(self, root):
        self.path = root / SONGLENGTHS
        self.path.parent.mkdir(parents=True)
        self.path.write_text("[Database]\n", "latin-1")

    def add(self, data: bytes, *seconds: float) -> None:
        """List ``data``'s songs as ``seconds`` long."""
        lens = " ".join(f"{int(s // 60)}:{s % 60:06.3f}" for s in seconds)
        with self.path.open("a", encoding="latin-1") as out:
            out.write(f"{hashlib.md5(data).hexdigest()}={lens}\n")


@pytest.fixture(autouse=True)
def songlengths(request, tmp_path_factory, monkeypatch):
    """Song lengths from a synthetic ``$HVSC`` tree, so no test fetches HVSC's;
    ``oracle`` tests read the real one."""
    if request.node.get_closest_marker("oracle"):
        return None
    lengths = Songlengths(tmp_path_factory.mktemp("hvsc"))
    monkeypatch.setenv("HVSC", str(lengths.path.parent.parent))
    return lengths


# PYSID_BACKENDS=native|python restricts the matrix (used to strain each engine alone).
BACKENDS = os.environ.get("PYSID_BACKENDS", "native,python").split(",")


@pytest.fixture(autouse=True, params=BACKENDS)
def backend(request, monkeypatch):
    """Run every test on jennings' native core and on deity_informant_6502's P-Code reference MPU."""
    monkeypatch.setattr(emu, "NATIVE", request.param == "native")
    machine = pytest.importorskip("vagrant_moses.machine")
    monkeypatch.setattr(machine, "NATIVE", machine.NATIVE and request.param == "native")
    return request.param


@pytest.fixture
def engines(backend, monkeypatch):
    """``run(fn)``: ``[fn() on the native core, fn() on the reference MPU]``; a test that
    compares the engines itself runs on the first backend of the matrix only."""
    if backend != BACKENDS[0]:
        pytest.skip("compares both engines itself")
    machine = pytest.importorskip("vagrant_moses.machine")
    built = machine.NATIVE

    def run(fn):
        out = []
        for native in (True, False):
            monkeypatch.setattr(emu, "NATIVE", native)
            monkeypatch.setattr(machine, "NATIVE", built and native)
            out.append(fn())
        return out

    return run


@pytest.fixture
def one_engine(backend):
    """An engine-independent test: run it on the reference engine only."""
    if backend != "python":
        pytest.skip("engine-independent")


@pytest.fixture(scope="session", name="real")
def fixture_real():
    """The verified real BASIC, CHARGEN and KERNAL by base and the booted-KERNAL image;
    skips only when their mirror is unreachable."""
    try:
        if roms.poweron_writes() is None:
            raise roms.RomFetchError("poweron: unavailable")
        return roms.load_roms(("basic", "chargen", "kernal"))
    except roms.RomFetchError as e:
        host = urlparse(
            os.environ.get("C64_ROM_MIRROR", roms.DEFAULT_ROM_MIRROR)
        ).hostname
        try:
            socket.getaddrinfo(host, 443)
        except OSError:
            pytest.skip(f"real ROMs unavailable offline ({e})")
        raise
