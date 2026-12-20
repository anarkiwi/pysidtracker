"""Tests for the HVSC fetch/resolve test helper."""

import hashlib
import io
import json
import tarfile
import urllib.error

import pytest

from pysidtracker import testing
from pysidtracker.testing import (
    CACHE_KINDS,
    default_cache,
    DEFAULT_MIRROR,
    ChecksumMismatch,
    TuneFetchError,
    fetch_archive_member,
    fetch_tune,
    fetch_verified,
    gather_tune_relpaths,
    resolve_tune,
)
from pysidtracker.testing import main as fetch_main

from .helpers import byte_render, zip_bytes

_SID = b"PSID" + b"\x00" * 60


class _FakeResp(io.BytesIO):
    def geturl(self):
        return "final"


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)


def _patch_urlopen(monkeypatch, fn):
    monkeypatch.setattr(testing.urllib.request, "urlopen", fn)


@pytest.mark.strain_exempt(
    kind="source", reason="reads the default HVSC mirror constant"
)
def test_default_mirror_constant():
    assert DEFAULT_MIRROR == "https://hvsc.brona.dk/HVSC/C64Music"


def test_fetch_tune_success_and_cache(monkeypatch, tmp_path):
    calls = []

    def fake(req, timeout=60):  # pylint: disable=unused-argument
        calls.append(req.full_url)
        return _FakeResp(_SID)

    _patch_urlopen(monkeypatch, fake)
    dest = fetch_tune("A/x.sid", cache_dir=tmp_path)
    assert dest.exists() and dest.read_bytes() == _SID
    assert len(calls) == 1
    # Second call is a cache hit: no new download.
    fetch_tune("A/x.sid", cache_dir=tmp_path)
    assert len(calls) == 1


def test_fetch_tune_not_sid_raises(monkeypatch, tmp_path):
    _patch_urlopen(monkeypatch, lambda *a, **k: _FakeResp(b"NOPE" + b"\x00" * 8))
    with pytest.raises(TuneFetchError):
        fetch_tune("A/x.sid", cache_dir=tmp_path)


def test_resolve_tune_cache_second(monkeypatch, tmp_path):
    monkeypatch.delenv("HVSC", raising=False)
    cache = tmp_path / "cache"
    (cache / "A").mkdir(parents=True)
    (cache / "A" / "x.sid").write_bytes(_SID)
    got = resolve_tune("A/x.sid", cache_dir=cache)
    assert got == cache / "A" / "x.sid"


def test_default_cache_kinds(monkeypatch, tmp_path):
    monkeypatch.setenv("PYSID_TUNECACHE", str(tmp_path / "c"))
    assert default_cache() == tmp_path / "c"
    assert [default_cache(k) for k in CACHE_KINDS] == [
        tmp_path / "c" / k for k in CACHE_KINDS
    ]
    with pytest.raises(ValueError, match="cache kind"):
        default_cache("hvsc")


def test_gather_tune_relpaths_from_a_manifest(tmp_path):
    (tmp_path / "t.py").write_text('T = "DEMOS/x.sid"\n', encoding="utf-8")
    manifest = tmp_path / "tunes.txt"
    manifest.write_text(
        "GAMES/y.sid\n\n  /MUSICIANS/z.sid a/b.sid notes.txt\n", encoding="utf-8"
    )
    assert gather_tune_relpaths([manifest]) == ["/MUSICIANS/z.sid", "GAMES/y.sid"]
    assert gather_tune_relpaths([tmp_path]) == ["DEMOS/x.sid"]


def test_gather_tune_relpaths_from_a_pathdiff_manifest(tmp_path):
    cases = [
        {"id": "a", "relpath": "MUSICIANS/X/x.sid", "song": 1},
        {"id": "b", "relpath": "GAMES/y.sid", "reason": "C/not_me.sid differs"},
        {"id": "c", "relpath": "bare.sid"},
        "D/neither.sid",
    ]
    (tmp_path / "pathdiff.json").write_text(json.dumps(cases), encoding="utf-8")
    (tmp_path / "one.json").write_text('{"relpath": "DEMOS/z.sid"}', encoding="utf-8")
    want = ["DEMOS/z.sid", "GAMES/y.sid", "MUSICIANS/X/x.sid"]
    assert gather_tune_relpaths([tmp_path]) == want
    assert gather_tune_relpaths([tmp_path / "pathdiff.json"]) == want[1:]


def test_fetch_main_caches_reachable_reports_missing(monkeypatch, tmp_path, capsys):
    def fake(req, timeout=60):  # pylint: disable=unused-argument
        if "good.sid" in req.full_url:
            return _FakeResp(_SID)
        raise urllib.error.HTTPError("u", 404, "nf", {}, None)

    _patch_urlopen(monkeypatch, fake)
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "t.py").write_text(
        'T = ["GAMES/good.sid", "GAMES/bad.sid"]\n', encoding="utf-8"
    )
    cache = tmp_path / "cache"
    assert fetch_main(["--cache", str(cache), "--tests", str(tests_dir)]) == 0
    assert (cache / "GAMES" / "good.sid").read_bytes() == _SID
    assert "GAMES/bad.sid" in capsys.readouterr().err


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _serve(monkeypatch, blobs):
    """Serve ``{url: bytes}``; return the list of fetched URLs."""
    fetched = []

    def fake(req, timeout=60):  # pylint: disable=unused-argument
        fetched.append(req.full_url)
        return _FakeResp(blobs[req.full_url])

    _patch_urlopen(monkeypatch, fake)
    return fetched


def test_fetch_verified_caches_while_it_verifies(monkeypatch, tmp_path):
    url = "https://x.example/get.php/1/rel.tar.gz"
    fetched = _serve(monkeypatch, {url: b"one"})
    dest = fetch_verified(url, _sha(b"one"), cache_dir=tmp_path)
    assert dest == tmp_path / "rel.tar.gz" and dest.read_bytes() == b"one"
    assert fetch_verified(url, _sha(b"one"), cache_dir=tmp_path) == dest
    assert len(fetched) == 1
    dest.write_bytes(b"torn")
    assert fetch_verified(url, _sha(b"one"), cache_dir=tmp_path).read_bytes() == b"one"
    assert len(fetched) == 1
    with pytest.raises(ChecksumMismatch, match="SHA-256"):
        fetch_verified(url, _sha(b"two"), cache_dir=tmp_path, name="other")
    assert not (tmp_path / "other").exists()


def test_download_retries_an_empty_body(monkeypatch):
    replies = [b"", b"data"]
    _patch_urlopen(monkeypatch, lambda *a, **k: _FakeResp(replies.pop(0)))
    assert testing._download("http://x/f") == b"data"
    _patch_urlopen(monkeypatch, lambda *a, **k: _FakeResp(b""))
    with pytest.raises(TuneFetchError, match="empty HTTP response"):
        testing._download("http://x/f", retries=2)


def _tgz(members, dirs=()):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in dirs:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            tf.addfile(info)
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize("pack", [zip_bytes, _tgz])
def test_fetch_archive_member_extracts_and_verifies(monkeypatch, tmp_path, pack):
    archive = pack({"rel/a/tune.swm": b"tune", "rel/b.swm": b"other"})
    url = "https://x.example/rel.pack"
    fetched = _serve(monkeypatch, {url: archive})
    args = (url, _sha(archive), "rel/a/tune.swm", _sha(b"tune"))
    dest = fetch_archive_member(*args, cache_dir=tmp_path)
    assert dest == tmp_path / "tune.swm" and dest.read_bytes() == b"tune"
    (tmp_path / "rel.pack").unlink()
    named = fetch_archive_member(*args, cache_dir=tmp_path, name="t-1.swm")
    assert named.read_bytes() == b"tune" and len(fetched) == 1
    assert fetch_archive_member(*args, cache_dir=tmp_path) == dest
    assert len(fetched) == 1
    fetch_archive_member(*args, cache_dir=tmp_path, name="t-2.swm", archive_name="r.z")
    assert (tmp_path / "r.z").read_bytes() == archive and len(fetched) == 1
    with pytest.raises(TuneFetchError, match="rel/b.swm: SHA-256"):
        fetch_archive_member(
            url, _sha(archive), "rel/b.swm", _sha(b"x"), cache_dir=tmp_path
        )
    with pytest.raises(KeyError):
        fetch_archive_member(
            url, _sha(archive), "rel/none", _sha(b""), cache_dir=tmp_path
        )


def test_fetch_archive_member_rejects_a_directory(monkeypatch, tmp_path):
    archive = _tgz({}, dirs=("rel/sub",))
    _serve(monkeypatch, {"https://x.example/r.tgz": archive})
    with pytest.raises(TuneFetchError, match="not a regular file"):
        fetch_archive_member(
            "https://x.example/r.tgz",
            _sha(archive),
            "rel/sub",
            _sha(b""),
            cache_dir=tmp_path,
        )


def _prg(value):
    # LDA #value; STA $D400; RTS (play at the load address)
    return bytes([0x00, 0x10, 0xA9, value, 0x8D, 0x00, 0xD4, 0x60])


def test_assert_decode_fidelity(songlengths):
    songlengths.add(_prg(5), 0.08)
    testing.assert_decode_fidelity(_prg(5), lambda d: d, render=byte_render(3))
    with pytest.raises(AssertionError, match="replays differently"):
        testing.assert_decode_fidelity(
            _prg(5), lambda d: _prg(6), render=byte_render(3), name="t"
        )


def test_songlengths_fetched_into_the_cache_once(monkeypatch, tmp_path):
    monkeypatch.delenv("HVSC")
    got = []

    def download(url):
        got.append(url)
        return f"{hashlib.md5(_prg(2)).hexdigest()}=0:01\n".encode()

    monkeypatch.setattr(testing, "_download", download)
    assert testing.song_length(_prg(2), hvsc=tmp_path) == 1.0
    assert testing.song_length(_prg(2), hvsc=tmp_path, local_env="") == 1.0
    assert got == [f"{DEFAULT_MIRROR}/DOCUMENTS/Songlengths.md5"]
    assert testing.songlengths_root(tmp_path) == tmp_path
    monkeypatch.setenv("HVSC", str(tmp_path / "missing"))
    assert testing.songlengths_root(tmp_path) == tmp_path


def test_checkout_supplies_pins_offline(tmp_path, monkeypatch):
    tree = tmp_path / "upstream"
    tree.mkdir()
    (tree / "renamed").write_bytes(b"from checkout")
    monkeypatch.setenv("FIXTURECACHE_SOURCES", str(tree))
    monkeypatch.setenv("FIXTURECACHE_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "1")
    _patch_urlopen(monkeypatch, lambda *a, **k: pytest.fail("unexpected request"))
    url = "https://csdb.dk/archive.zip"
    sha = _sha(b"from checkout")
    member = fetch_archive_member(
        url, _sha(b"unavailable"), "sub/song", sha, cache_dir=tmp_path / "one"
    )
    assert member.read_bytes() == b"from checkout"
    (tree / "renamed").unlink()
    assert (
        fetch_verified(url, sha, cache_dir=tmp_path / "two").read_bytes()
        == member.read_bytes()
    )
    with pytest.raises(TuneFetchError):
        fetch_verified(url, _sha(b"absent"), cache_dir=tmp_path / "two")
    with pytest.raises(TuneFetchError, match="offline"):
        fetch_tune("song.sid", cache_dir=tmp_path / "two")


def test_existing_archive_offline(tmp_path, monkeypatch):
    archive = zip_bytes({"sub/item": b"music"})
    (tmp_path / "old.zip").write_bytes(archive)
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "1")
    path = fetch_archive_member(
        "https://host/download",
        _sha(archive),
        "sub/item",
        _sha(b"music"),
        archive_name="old.zip",
        cache_dir=tmp_path,
    )
    assert path.read_bytes() == b"music"
