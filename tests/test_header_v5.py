"""PSID/RSID v5 header fields: multi-SID layouts, metadata strings, song lengths."""

import pytest
from hypothesis import given, strategies as st

from pysidtracker import (
    SidFormatError,
    SidImage,
    decode_song_lengths,
    encode_song_lengths,
    pack_multi_sid_config,
    parse_sid_header,
    v5_sid_addresses,
    write_psid,
)
from pysidtracker.header import decode_v5_metadata, encode_v5_metadata

from .helpers import build_psid

pytestmark = pytest.mark.usefixtures("one_engine")

# The spec's "Max SID chips" table (standard SID #2 start).
MAX_SIDS = {0: 15, 1: 15, 2: 12, 3: 6, 4: 15, 5: 12, 6: 4}

# The leading addresses each configuration's row of the spec lists.
SPEC_ROWS = {
    0: (0xD400, 0xD420, 0xD440, 0xD460, 0xD480),
    1: (0xD400, 0xD440, 0xD480, 0xD4C0, 0xD500),
    2: (0xD400, 0xD480, 0xD500, 0xD580, 0xD600),
    3: (0xD400, 0xD500, 0xD600, 0xD700, 0xDE00, 0xDF00),
    4: (0xD400, 0xD420, 0xD480, 0xD4A0, 0xD500),
    5: (0xD400, 0xD420, 0xD500, 0xD520, 0xD600),
    6: (0xD400, 0xD500, 0xDE00, 0xDF00),
}


def _v5(**kwargs):
    fields = {"load": 0x1000, "init": 0x1000, "play": 0x1003, "image": b"\x60"}
    fields.update(kwargs)
    return write_psid(version=5, **fields)


@pytest.mark.strain_exempt(reason="checks the spec's address rows and maxima")
def test_standard_start_matches_spec_rows_and_maxima():
    for config, row in SPEC_ROWS.items():
        addrs = v5_sid_addresses(config)
        assert addrs[: len(row)] == row
        assert len(addrs) == MAX_SIDS[config]
        assert all(a <= 0xD7E0 or 0xDE00 <= a <= 0xDFE0 for a in addrs)


def test_explicit_start_examples():
    assert v5_sid_addresses(3, 0xE0) == (0xD400, 0xDE00, 0xDF00)
    assert v5_sid_addresses(0, 0x60)[:4] == (0xD400, 0xD600, 0xD620, 0xD640)
    assert v5_sid_addresses(4, 0x50)[:4] == (0xD400, 0xD500, 0xD520, 0xD580)
    assert v5_sid_addresses(3, 0x41) == v5_sid_addresses(3)


def test_reserved_config_rejected():
    with pytest.raises(SidFormatError, match="reserved"):
        v5_sid_addresses(7)
    with pytest.raises(SidFormatError, match="reserved"):
        parse_sid_header(_v5(second_sid=0x72))


def test_header_resolves_v5_layout_and_models():
    second, third = pack_multi_sid_config(4, 6)
    header = parse_sid_header(_v5(second_sid=second, third_sid=third, flags=0x120))
    assert header.sid_addresses == (0xD400, 0xD500, 0xDE00, 0xDF00)
    assert header.is_multi_sid
    assert header.sid_model_codes == (2, 2, 2, 2)
    assert header.sid_panning == "RLRL"
    assert not header.fm_opl
    assert pack_multi_sid_config(1, 6) == (0, 0)
    assert parse_sid_header(_v5()).sid_addresses == (0xD400,)


def test_too_many_sids_rejected():
    with pytest.raises(SidFormatError, match="cannot place"):
        pack_multi_sid_config(5, 6)
    with pytest.raises(SidFormatError, match="places 4"):
        parse_sid_header(_v5(second_sid=0x65))


def test_fm_opl_page_overlap_rejected():
    second, third = pack_multi_sid_config(3, 3)
    with pytest.raises(SidFormatError, match="OPL"):
        parse_sid_header(_v5(second_sid=0x36, flags=0x800))
    header = parse_sid_header(
        _v5(second_sid=second, third_sid=third, flags=0x800, kind="RSID", play=0)
    )
    assert header.fm_opl and header.sid_addresses == (0xD400, 0xD500, 0xD600)


def test_v3_v4_address_bytes_validated():
    def addrs(version, second, third, flags=0):
        sid = bytearray(build_psid(b"\x60", 0x1000, version=version, flags=flags))
        sid[0x7A:0x7C] = bytes((second, third))
        return parse_sid_header(bytes(sid))

    assert addrs(3, 0x42, 0x50).sid_addresses == (0xD400, 0xD420)
    assert addrs(4, 0x43, 0xE0).sid_addresses == (0xD400, 0xDE00)
    assert addrs(4, 0x50, 0x50).sid_addresses == (0xD400, 0xD500)
    assert addrs(4, 0x80, 0x00).sid_addresses == (0xD400,)
    assert not addrs(4, 0x80, 0x00).is_multi_sid
    assert addrs(2, 0x42, 0x50).sid_addresses == (0xD400,)
    assert addrs(4, 0x42, 0xE0, 0x290).sid_model_codes == (1, 2, 2)
    assert addrs(4, 0x00, 0xE0, 0x290).sid_model_codes == (1, 2)
    assert addrs(4, 0x42, 0xE0, 0x2D0).sid_panning == "LRL"


def test_metadata_layouts():
    area = bytearray(96)
    area[0:32] = b"TitleThatIsExactly32OfCharacters"
    area[32:38] = b"Author"
    area[64:72] = b"Released"
    assert decode_v5_metadata(bytes(area)) is None
    sid = bytearray(_v5())
    sid[0x16:0x76] = area
    header = parse_sid_header(bytes(sid))
    assert (header.name, header.author, header.released) == (
        "TitleThatIsExactly32OfCharacters",
        "Author",
        "Released",
    )
    name, author = "N" * 40, "A" * 20
    area = encode_v5_metadata(name, author, "R")
    assert area.index(b"A") == 41 + (64 - 40 - 20 - 2) // 2
    assert area[64:65] == b"R"
    area = encode_v5_metadata("N", "A" * 20, "R" * 40)
    assert area.index(b"A") == 32 and area.index(b"R") == 96 - 40
    area = encode_v5_metadata("N" * 33, "A" * 30, "R" * 30)
    assert area.index(b"R") == 66 and area[-1:] == b"R"
    for bad in (("N" * 60, "A" * 30, "R" * 10), ("N" * 40, "", "R")):
        with pytest.raises(SidFormatError, match="does not fit"):
            encode_v5_metadata(*bad)


@given(
    st.text(st.characters(min_codepoint=1, max_codepoint=255), min_size=1),
    st.text(st.characters(min_codepoint=1, max_codepoint=255), min_size=1),
    st.text(st.characters(min_codepoint=1, max_codepoint=255), min_size=1),
)
def test_metadata_round_trips(name, author, released):
    try:
        raw = _v5(name=name, author=author, released=released)
    except SidFormatError:
        assert len(name) + len(author) + len(released) + 2 > 96
        return
    header = parse_sid_header(raw)
    assert (header.name, header.author, header.released) == (name, author, released)
    assert parse_sid_header(header.to_bytes() + b"\x60").name == name


@pytest.mark.strain_exempt(reason="checks the spec's song-length example values")
def test_song_lengths_spec_example():
    table = bytes.fromhex("024405540116081001040158025904220143042302090617")
    lengths = decode_song_lengths(table)
    assert lengths == (164554, 76810, 64158, 179422, 103423, 129617)
    assert encode_song_lengths(lengths) == table


def test_song_lengths_reject_bad_bcd():
    for table in ("0A000000", "00600000", "00001000", "000009A9"):
        with pytest.raises(SidFormatError):
            decode_song_lengths(bytes.fromhex(table))


@pytest.mark.strain_exempt(reason="checks the table is cut from the loaded image")
def test_song_lengths_excluded_from_payload():
    raw = _v5(songs=2, song_lengths=(1500, 61001), image=b"\xea\xea\x60")
    header = parse_sid_header(raw)
    assert header.flags & 0x400 and header.song_lengths == (1500, 61001)
    assert raw.endswith(header.song_length_bytes())
    image = SidImage.from_bytes(raw)
    assert image.image == b"\xea\xea\x60" and image.end == 0x1003


def test_song_lengths_need_v5_and_one_per_song():
    with pytest.raises(SidFormatError, match="v5"):
        write_psid(load=0x1000, init=0, play=0, image=b"", song_lengths=(1,))
    with pytest.raises(SidFormatError, match="one length per song"):
        _v5(songs=2, song_lengths=(1,))
    with pytest.raises(SidFormatError, match="out of range"):
        encode_song_lengths([100 * 60_000])
    header = parse_sid_header(_v5(songs=40, song_lengths=[0] * 40))
    with pytest.raises(SidFormatError, match="overlaps"):
        parse_sid_header(header.to_bytes())
