"""The ``hvsc`` / ``sidtrace_oracle`` / ``disk_prgs`` / ``c64_roms`` pytest11 fixtures.

Exercised end to end with ``pytester``, so a dependent suite gets the retriever
fixtures with no conftest of its own -- just by installing pysidtracker.
"""

import hashlib
import urllib.error

import pytest
import vagrant_moses.roms as vm_roms

from pysidtracker import testing
from pysidtracker.roms import ROMS

from .helpers import build_disk

_SID = b"PSID" + b"\x00" * 60


def _offline(*_args, **_kwargs):
    raise urllib.error.URLError("offline")


@pytest.fixture(name="run")
def fixture_run(pytester, tmp_path, monkeypatch):
    """``run(source, **outcomes)``: run test module ``source`` in-process (no cache
    plugin) against a fresh ``$PYSID_TUNECACHE`` and no ``$HVSC``; assert its outcomes.
    """
    monkeypatch.delenv("HVSC", raising=False)
    monkeypatch.setenv("PYSID_TUNECACHE", str(tmp_path / "cache"))

    def run(source, **outcomes):
        pytester.makepyfile(source)
        pytester.runpytest_inprocess("-p", "no:cacheprovider").assert_outcomes(
            **outcomes
        )

    return run


@pytest.mark.parametrize(
    "env, ini",
    [("HVSC", None), ("MY_HVSC", "[pytest]\nhvsc_local_envs = MY_HVSC\n")],
    ids=["default_env", "ini_env"],
)
def test_hvsc_fixture_resolves_local(run, pytester, tmp_path, monkeypatch, env, ini):
    tree = tmp_path / "tree"
    (tree / "A").mkdir(parents=True)
    (tree / "A" / "x.sid").write_bytes(_SID)
    if ini:
        pytester.makeini(ini)
    monkeypatch.setenv(env, str(tree))
    run(
        """
        def test_it(hvsc):
            path = hvsc("A/x.sid")
            assert path.exists()
            assert hvsc.read("A/x.sid")[:4] == b"PSID"
        """,
        passed=1,
    )


def test_hvsc_fixture_raises_when_unreachable(run, monkeypatch):
    monkeypatch.setattr(testing.time, "sleep", lambda *_: None)
    monkeypatch.setattr(testing.urllib.request, "urlopen", _offline)
    run(
        """
        import pytest
        from pysidtracker.testing import TuneFetchError

        def test_it(hvsc):
            with pytest.raises(TuneFetchError):
                hvsc("A/missing.sid")
        """,
        passed=1,
    )


def test_disk_prgs_fixture_reads_d64(run, monkeypatch):
    d64 = build_disk([("TUNE", b"\x00\x20abc", 0x82)])
    monkeypatch.setattr(testing, "_download", lambda url, **k: d64)
    run(
        """
        def test_it(disk_prgs):
            files = disk_prgs("http://example/game.d64")
            assert [f.name for f in files] == ["TUNE"]
            assert files[0].prg == b"\\x00\\x20abc"
        """,
        passed=1,
    )


def test_c64_roms_fixture_resolves_local_and_skips_what_is_missing(
    run, tmp_path, monkeypatch
):
    kernal = b"\xea" * 0x2000
    local = tmp_path / "vice"
    local.mkdir()
    (local / "kernal-901227-03.bin").write_bytes(kernal)
    monkeypatch.setenv("C64_ROMS", str(local))
    monkeypatch.setitem(
        ROMS,
        "kernal",
        ROMS["kernal"]._replace(sha256=hashlib.sha256(kernal).hexdigest()),
    )
    monkeypatch.setattr(
        vm_roms,
        "_download",
        lambda url, **k: (_ for _ in ()).throw(vm_roms.RomFetchError("offline")),
    )
    run(
        """
        import pytest

        def test_it(c64_roms):
            assert c64_roms.available(("kernal",))
            assert c64_roms("kernal").read_bytes() == b"\\xea" * 0x2000
            assert bytes(c64_roms.image(("kernal",))[0xE000:]) == b"\\xea" * 0x2000

        def test_missing(c64_roms):
            if not c64_roms.available():
                pytest.skip("C64 ROMs unavailable (offline, not cached)")
            assert False, "should have skipped"
        """,
        passed=1,
        skipped=1,
    )


def test_native_fixture_resolves_when_warm_and_none_when_cold(run, tmp_path):
    data = b"\x00GOAT\x01"
    native_dir = tmp_path / "cache" / "native"
    (native_dir / "dl" / "777").mkdir(parents=True)
    (native_dir / "dl" / "777" / "101_Blitz.sng").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    (native_dir / "SHA256SUMS.txt").write_text(
        f"{sha}  dl/777/101_Blitz.sng  https://csdb.dk/x\n", encoding="utf-8"
    )
    run(
        f"""
        def test_it(native):
            path = native("{sha}")
            assert path is not None and path.read_bytes() == b"\\x00GOAT\\x01"
            assert native.available("{sha}") is True

        def test_cold(native):
            assert native("f" * 64) is None
            assert native.available("f" * 64) is False
        """,
        passed=2,
    )
