"""Release-media reading (vagrant-moses readers), ``media extract`` and disk fetches."""

import gzip

import pytest

from vagrant_moses.media import MediaError

from pysidtracker import D64File, maincli, read_d64, testing
from pysidtracker.testing import fetch_disk, fetch_prgs

from .helpers import build_disk, build_t64, zip_bytes

PRG, SEQ, LOCKED_PRG = 0x82, 0x81, 0xC2
TUNE = b"\x00\x20" + bytes(range(256)) * 3
NESTED = zip_bytes(
    {
        "rel/disk.d64.gz": gzip.compress(build_disk([("ON DISK", TUNE, PRG)])),
        "rel/tape.t64": build_t64([("ONE", b"\x01\x08ab"), ("TWO", b"\x00\xc0cde")]),
        "rel/bare.prg": b"\x00\x10z",
    }
)


def test_read_d64_rejects_a_short_image():
    with pytest.raises(MediaError, match="not a disk image"):
        read_d64(bytes(1000))


def test_media_extract_writes_each_prg_and_its_index_line(tmp_path, capsys):
    src = tmp_path / "dl"
    src.mkdir()
    (src / "rel.zip").write_bytes(zip_bytes({"d.d64": build_disk([("T", TUNE, PRG)])}))
    out = tmp_path / "prg"
    assert maincli.main(["media", "extract", str(src), "-o", str(out)]) == 0
    assert (out / "rel.zip" / "d.d64" / "T").read_bytes() == TUNE
    line = capsys.readouterr().out.split()
    assert line[1:] == [str(len(TUNE)), "$2000", "rel.zip/d.d64/T"]
    (src / "rel.zip").unlink()
    (src / "r.zip").write_bytes(NESTED)
    assert maincli.main(["media", "extract", str(src), "-o", str(out)]) == 0
    assert [row.split(None, 3)[3] for row in capsys.readouterr().out.splitlines()] == [
        "r.zip/rel/disk.d64/ON_DISK",
        "r.zip/rel/tape.t64/ONE",
        "r.zip/rel/tape.t64/TWO",
        "r.zip/rel/bare.prg",
    ]
    assert (out / "r.zip" / "rel" / "tape.t64" / "TWO").read_bytes() == b"\x00\xc0cde"


def test_media_extract_fails_on_unreadable_media(tmp_path, capsys):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"PK\x03\x04broken")
    assert maincli.main(["media", "extract", str(bad), "-o", str(tmp_path)]) == 1
    assert "1 unreadable media" in capsys.readouterr().err


@pytest.mark.parametrize(
    "geometry, error_block, first_track",
    [
        ("d64", False, 1),
        ("d64", True, 1),
        ("d64-40", True, 36),
        ("d64-42", False, 41),
        ("d71", True, 36),
        ("d81", False, 41),
    ],
)
def test_fetch_disk_raw_and_prgs_of_every_geometry(
    monkeypatch, tmp_path, geometry, error_block, first_track
):
    d64 = build_disk([("TUNE", TUNE, PRG)], geometry, error_block, first_track)
    monkeypatch.setattr(testing, "_download", lambda url, **k: d64)
    path = fetch_disk("http://x/game.d64", cache_dir=tmp_path)
    assert path.name == "game.d64" and path.read_bytes() == d64
    monkeypatch.setattr(
        testing, "_download", lambda *a, **k: pytest.fail("should be cached")
    )
    assert fetch_prgs("http://x/game.d64", cache_dir=tmp_path) == [
        D64File("TUNE", TUNE)
    ]


def test_fetch_disk_from_zip_member(monkeypatch, tmp_path):
    blob = zip_bytes({"release/withtunes.d64": build_disk([("T", b"\x00\x20z", PRG)])})
    monkeypatch.setattr(testing, "_download", lambda url, **k: blob)
    path = fetch_disk("http://x/rel.zip", cache_dir=tmp_path, member="withtunes.d64")
    assert path.name == "withtunes.d64" and read_d64(path.read_bytes())[0].name == "T"


def test_fetch_disk_zip_missing_member_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        testing, "_download", lambda url, **k: zip_bytes({"other.txt": b""})
    )
    with pytest.raises(testing.TuneFetchError, match="no withtunes.d64"):
        fetch_disk("http://x/rel.zip", cache_dir=tmp_path, member="withtunes.d64")
