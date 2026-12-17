"""pysidtracker.dis_cli: SID files as dejennings images, and ``pysidtracker dis``."""

import os
import random
from pathlib import Path

import dejennings as dj
import pytest

from pysidtracker import maincli
from pysidtracker.dis_cli import load, sid_image
from pysidtracker.header import write_psid

GI = Path(os.environ.get("PYSID_GI", "/scratch/claude/anarkiwi/re/gravity-inversion"))
HVSC = Path(os.environ.get("PYSID_HVSC", "/scratch/datasets/hvsc"))
CURATED = {
    "commando": GI / "tunes" / "commando" / "build" / "ref.sid",
    "automatas": GI / "fixtures" / "Automatas.sid",
    "ghouls": GI / "fixtures" / "Ghouls_n_Ghosts.sid",
    "incoherent": GI / "fixtures" / "Incoherent_Nightmare_tune_2.sid",
    "emomyst": GI / "fixtures" / "Emomyst.sid",
}

pytestmark = pytest.mark.usefixtures("one_engine")


def _psid(
    kind="PSID", load_at=0x1000, init=0x1000, play=0x1003, body=b"\x60\x00\x00\x60"
):
    return write_psid(
        kind=kind, load=load_at, init=init, play=play, image=body, songs=3, name="Tune"
    )


def test_header_entries_and_ports():
    data = bytearray(_psid(init=0xA000, play=0xA003, load_at=0xA000))
    img = sid_image(bytes(data))
    assert img.kind == "psid" and img.merged() == [(0xA000, 0xA004)]
    assert img.entries == {0xA000: "init", 0xA003: "play"}
    assert img.ports[0xA000] == 0x36 and img.header["name"] == "Tune"
    assert img.header["songs"] == 3
    assert {0xA000, 0xA003} <= set(dj.descend(img).insns)
    rsid = sid_image(_psid("RSID", play=0))
    assert rsid.kind == "rsid" and rsid.entries == {0x1000: "init"}
    assert rsid.ports[0x1000] == 0x37


def test_jump_slots_are_entries():
    body = b"\x4c\x09\x10\x4c\x0a\x10\x4c\x0b\x10\x60\x60\x60"
    img = sid_image(_psid(init=0, play=0, body=body))
    assert img.entries == {0x1000: "init", 0x1003: "slot", 0x1006: "slot"}


def test_rsid_basic_program_starts_at_its_sys_line():
    body = b"\x0b\x08\x0a\x00\x9e2061\x00\x00\x00\x60"
    img = sid_image(_psid("RSID", load_at=0x0801, init=0, play=0, body=body))
    assert img.kind == "rsid" and img.entries == {2061: "sys", 0x0801: "init"}
    assert img.extents[0].name == "BASIC"


def test_unreadable_sid_is_a_load_error(tmp_path):
    with pytest.raises(dj.LoadError):
        sid_image(b"PSID" + bytes(4))
    prg = tmp_path / "p.prg"
    prg.write_bytes(b"\x00\xc0\x60")
    assert load(prg).kind == "prg" and load(str(prg), 0x2000).merged() == [
        (0x2000, 0x2003)
    ]
    with pytest.raises(dj.LoadError):
        load(tmp_path / "missing.sid")


def test_dis_runs_dejennings_on_a_sid(tmp_path, capsys):
    sid = tmp_path / "t.sid"
    sid.write_bytes(_psid(body=b"\x4c\x06\x10\x4c\x06\x10\x60"))
    assert (
        maincli.main(["dis", "trace", str(sid), "--init", "--play", "2", "--quiet"])
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("INIT $1000") and out.count("PLAY $1003") == 2
    assert maincli.main(["dis", "dis", str(sid), "--source", "--check"]) == 0
    assert "jmp" in capsys.readouterr().out.lower()
    bad = tmp_path / "bad.sid"
    bad.write_bytes(b"PSID" + bytes(4))
    with pytest.raises(SystemExit) as exc:
        maincli.main(["dis", "info", str(bad)])
    assert exc.value.code == 1
    assert "pysidtracker dis: error:" in capsys.readouterr().err


@pytest.mark.parametrize("name", sorted(CURATED))
def test_curated_tunes_round_trip(name):
    path = CURATED[name]
    if not path.exists():
        pytest.skip(f"gravity-inversion tune {name} absent")
    img = sid_image(path.read_bytes())
    lst = dj.descend(img)
    dj.roundtrip(lst)
    assert not lst.unresolved or name == "incoherent"
    assert all(e in lst.insns for e, w in img.entries.items() if w in ("init", "play"))
    dj.roundtrip(dj.linear(img))


def test_hvsc_sample_round_trips():
    root = HVSC / "C64Music" / "MUSICIANS" / "H" / "Hubbard_Rob"
    if not root.is_dir():
        pytest.skip("HVSC absent")
    tunes = sorted(root.glob("*.sid"))
    for path in random.Random(5).sample(tunes, 4):
        dj.roundtrip(dj.descend(sid_image(path.read_bytes())))
