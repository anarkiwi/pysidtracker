"""PSID/RSID (``.sid``) container-header parsing.

The outer SID *container* is a big-endian header (documented at
https://www.hvsc.c64.org/download/C64Music/DOCUMENTS/SID_file_format.txt)
wrapping a raw C64 memory image (player code + song data). Every parser in the
family unwraps this identically; :func:`parse_sid_header` is that one
implementation.

The header's advertised load/init/play addresses and subtune count are *not*
trustworthy for packed, relocating, or crunched tunes -- the real layout only
exists after the init routine runs. This module resolves the on-disk fields;
:mod:`pysidtracker.detect` handles the untrustworthy-header problem.
"""

from __future__ import annotations

import struct
import dataclasses
from dataclasses import dataclass

from vagrant_moses import memmap as mm

from .errors import SidFormatError
from .panning import MAX_SIDS, panning_from_flags

PSID_MAGIC = b"PSID"
RSID_MAGIC = b"RSID"

# Field offsets within the (big-endian) SID container header.
_MAGIC_POS = 0x00
_VERSION_POS = 0x04
_DATA_OFFSET_POS = 0x06
_LOAD_ADDRESS_POS = 0x08
_INIT_ADDRESS_POS = 0x0A
_PLAY_ADDRESS_POS = 0x0C
_SONGS_POS = 0x0E
_START_SONG_POS = 0x10
_SPEED_POS = 0x12
_NAME_POS = 0x16
_AUTHOR_POS = 0x36
_RELEASED_POS = 0x56
_STR_LEN = 0x20
_FLAGS_POS = 0x76
_SECOND_SID_POS = 0x7A  # v3-v4: 2nd SID address byte; v5: multiSidConfig
_THIRD_SID_POS = 0x7B  # v4: 3rd SID address byte; v5: sidAddressConfigStart
_V2_HEADER_LEN = 0x7C  # PSID/RSID v2 header size (data follows immediately)
_META_LEN = 3 * _STR_LEN  # v5: name, author and released share this area

FLAG_SONG_LENGTHS = 1 << 10  # v5: song-length table appended after the payload
FLAG_FM_OPL = 1 << 11  # v5: needs an SFX Sound Expander compatible OPL at $DFxx
_SONG_LENGTH_SIZE = 4
# v5 multiSidConfig bits 4-7: the address steps applied cyclically from SID #1.
_V5_STEPS = {
    0: (0x20,),
    1: (0x40,),
    2: (0x80,),
    3: (0x100,),
    4: (0x20, 0x60),
    5: (0x20, 0xE0),
    6: (0x100, 0x300),
}
# A SID decodes in the SID window or an expansion-port I/O page, on a $20 boundary.
_LOW_SID_LAST = mm.SID_LAST + 1 - mm.SID_STRIDE
_HIGH_SID_LAST = mm.IO_LAST + 1 - mm.SID_STRIDE


def _u16be(data: bytes, pos: int) -> int:
    return (data[pos] << 8) | data[pos + 1]


def decode_cstr(raw: bytes) -> str:
    """Decode a C64 fixed-field string: bytes up to the first NUL, latin-1."""
    return raw.split(b"\0", 1)[0].decode("latin-1")


def encode_cstr(text: str, size: int, pad: bytes = b"\x00") -> bytes:
    """Encode ``text`` as a ``size``-byte latin-1 fixed field, right-padded.

    Raises :class:`SidFormatError` if the encoded text does not fit in ``size``
    bytes (one byte is reserved for the pad terminator, so ``len < size``).
    """
    raw = text.encode("latin-1", "replace")
    if len(raw) >= size:
        raise SidFormatError(f"string {text!r} does not fit in {size} bytes")
    return raw.ljust(size, pad)


def _sid_address(value: int) -> int:
    return mm.IO_BASE | value << 4


def valid_sid_address_byte(value: int) -> bool:
    """True for a header SID address byte (``$Dxx0``'s middle) the spec allows: a
    ``$20``-aligned SID above the first ($D420-$D7E0) or in the expansion-port I/O
    pages ($DE00-$DFE0)."""
    addr = _sid_address(value)
    return addr % mm.SID_STRIDE == 0 and (
        mm.SID_BASE < addr <= _LOW_SID_LAST or mm.IO1_BASE <= addr <= _HIGH_SID_LAST
    )


def v5_sid_addresses(config: int, start: int = 0) -> tuple:
    """Every SID base a v5 ``multiSidConfig`` address configuration generates,
    SID #1 at $D400 first, capped at :data:`MAX_SIDS`.

    ``config`` is ``multiSidConfig`` bits 4-7 and ``start`` the
    ``sidAddressConfigStart`` byte (an invalid one selects the standard start).
    Raises :class:`SidFormatError` for a reserved configuration.
    """
    steps = _V5_STEPS.get(config)
    if steps is None:
        raise SidFormatError(f"reserved v5 SID address configuration {config}")
    addrs = [mm.SID_BASE]
    if valid_sid_address_byte(start):
        addr, index = _sid_address(start), 0
    else:
        addr, index = _advance(mm.SID_BASE, steps[0]), 1
    while addr is not None and len(addrs) < MAX_SIDS:
        addrs.append(addr)
        addr = _advance(addr, steps[index % len(steps)])
        index += 1
    return tuple(addrs)


def _advance(addr: int, step: int):
    nxt = addr + step
    if addr <= _LOW_SID_LAST < nxt:
        nxt += mm.IO1_BASE - (mm.SID_LAST + 1)
    return nxt if nxt <= _HIGH_SID_LAST else None


def pack_multi_sid_config(count: int, config: int, start: int = 0) -> tuple:
    """The v5 ``(multiSidConfig, sidAddressConfigStart)`` bytes for ``count`` SIDs
    on address ``config``; ``(0, 0)`` for a single SID."""
    if count <= 1:
        return 0, 0
    if len(v5_sid_addresses(config, start)) < count:
        raise SidFormatError(
            f"v5 SID address configuration {config} cannot place {count} SIDs"
        )
    return count | config << 4, start


def decode_v5_metadata(area: bytes):
    """``(name, author, released)`` from a v5 96-byte metadata area, or ``None``
    when the variable-length layout does not yield three non-empty fields (the
    reader then falls back to the fixed 32-byte fields)."""
    fields, pos = [], 0
    for index in range(3):
        while index and pos < len(area) and area[pos] == 0:
            pos += 1
        end = area.find(b"\0", pos)
        if end < 0:
            end = len(area) if index == 2 else -1
        if end <= pos:
            return None
        fields.append(area[pos:end].decode("latin-1"))
        pos = end
    return tuple(fields)


def encode_v5_metadata(name: str, author: str, released: str) -> bytes:
    """The 96-byte v5 metadata area for the three strings, laid out as the
    spec's writer recommendation places them."""
    raws = [t.encode("latin-1", "replace") for t in (name, author, released)]
    n, a, r = (len(raw) for raw in raws)
    long_field = max(n, a, r) > _STR_LEN
    if long_field and (n + a + r + 2 > _META_LEN or not all(raws)):
        raise SidFormatError(
            f"v5 metadata {name!r}, {author!r}, {released!r} does not fit"
        )
    author_at, released_at = _STR_LEN, 2 * _STR_LEN
    if long_field and r <= _STR_LEN and n + a + 2 <= 2 * _STR_LEN:
        author_at = n + 1 + (2 * _STR_LEN - n - a - 2) // 2
    elif long_field and n < _STR_LEN and a + r + 1 <= 2 * _STR_LEN:
        released_at = _META_LEN - r
    elif long_field:
        author_at = n + 1 + (_META_LEN - n - a - r - 2) // 2
        released_at = _META_LEN - r
    area = bytearray(_META_LEN)
    for at, raw in zip((0, author_at, released_at), raws):
        area[at : at + len(raw)] = raw
    return bytes(area)


def _bcd(value: int) -> int:
    digits = [value >> shift & 0xF for shift in (12, 8, 4, 0)]
    if max(digits) > 9:
        raise SidFormatError(f"song length word {value:#06x} is not BCD")
    return int("".join(map(str, digits)))


def decode_song_lengths(table: bytes) -> tuple:
    """Milliseconds per song from a v5 song-length table (4 bytes a song:
    BCD ``MMSS`` then BCD ``0mmm``)."""
    out = []
    for pos in range(0, len(table), _SONG_LENGTH_SIZE):
        mmss, millis = _bcd(_u16be(table, pos)), _bcd(_u16be(table, pos + 2))
        if mmss % 100 > 59 or millis > 999:
            raise SidFormatError(f"song length {mmss:04d}.{millis:04d} out of range")
        out.append(((mmss // 100) * 60 + mmss % 100) * 1000 + millis)
    return tuple(out)


def encode_song_lengths(lengths) -> bytes:
    """The v5 song-length table for ``lengths`` in milliseconds (the inverse of
    :func:`decode_song_lengths`)."""
    out = bytearray()
    for ms in lengths:
        minutes, rest = divmod(int(ms), 60_000)
        if not 0 <= minutes <= 99:
            raise SidFormatError(f"song length {ms} ms out of range")
        seconds, millis = divmod(rest, 1000)
        out += bytes.fromhex(f"{minutes:02d}{seconds:02d}0{millis:03d}")
    return bytes(out)


# Back-compat alias for the private name earlier callers imported.
_decode_str = decode_cstr


@dataclass
class SidHeader:
    """Decoded SID-container header fields.

    :attr:`load_address` is the raw header field (``0`` for the common
    "load address lives in the first two bytes of the data" case);
    :attr:`real_load_address` is the resolved C64 address the image loads at and
    :attr:`data_start` is the file offset of the first byte of that image.
    """

    magic: bytes
    version: int
    data_offset: int
    load_address: int
    init_address: int
    play_address: int
    songs: int
    start_song: int
    name: str
    author: str
    released: str
    flags: int
    second_sid: int
    third_sid: int
    real_load_address: int
    data_start: int
    speed: int = 0
    song_lengths: tuple = ()

    def cia_speed(self, song: int) -> bool:
        """True when song ``song`` (0-based) plays on a CIA timer rather than the
        video frame: its bit of ``speed``, the last bit standing for songs 32 on."""
        return bool(self.speed >> min(song, 31) & 1)

    @property
    def is_psid(self) -> bool:
        return self.magic == PSID_MAGIC

    @property
    def is_rsid(self) -> bool:
        return self.magic == RSID_MAGIC

    @property
    def is_ntsc(self) -> bool:
        """True when a v2+ header's clock bits (``flags`` bits 2-3) say NTSC only."""
        return self.version >= 2 and (self.flags >> 2) & 3 == 2

    @property
    def is_multi_sid(self) -> bool:
        """True if the header advertises more than one SID chip."""
        return len(self.sid_addresses) > 1

    @property
    def sid_addresses(self) -> tuple:
        """Base address of every SID chip the header describes, $D400 first.

        v3/v4 name the 2nd/3rd SID directly (an invalid byte, or a 3rd equal to
        the 2nd, means no such chip); v5 generates them from ``multiSidConfig``
        and ``sidAddressConfigStart``.
        """
        return tuple(addr for addr, _ in self._chips())

    @property
    def sid_model_codes(self) -> tuple:
        """The 2-bit ``flags`` SID-model code of each chip in :attr:`sid_addresses`
        order: v3/v4 give the 2nd and 3rd their own (bits 6-7, 8-9), v5 gives every
        chip the 1st's (bits 4-5)."""
        return tuple(code for _, code in self._chips())

    def _chips(self) -> list:
        first = self.flags >> 4 & 3
        if self.version >= 5:
            return [(a, first) for a in _v5_layout(self.second_sid, self.third_sid)]
        chips = [(mm.SID_BASE, first)]
        extra = zip((self.second_sid, self.third_sid), (6, 8))
        for value, shift in list(extra)[: max(0, self.version - 2)]:
            addr = _sid_address(value)
            if valid_sid_address_byte(value) and addr not in dict(chips):
                chips.append((addr, self.flags >> shift & 3))
        return chips

    @property
    def sid_panning(self) -> str:
        """``L``/``C``/``R`` per chip from the v5 panning layout and mode
        (``flags`` bits 6-9); earlier versions use the standard direct layout."""
        flags = self.flags if self.version >= 5 else 0
        return panning_from_flags(flags, len(self.sid_addresses))

    @property
    def fm_opl(self) -> bool:
        """True when a v5 header needs an FM OPL chip at $DF00-$DFFF."""
        return self.version >= 5 and bool(self.flags & FLAG_FM_OPL)

    @property
    def trailer_size(self) -> int:
        """Bytes of v5 song-length table following the C64 payload."""
        return _SONG_LENGTH_SIZE * len(self.song_lengths)

    def song_length_bytes(self) -> bytes:
        """The encoded song-length table a v5 file appends after its payload."""
        return encode_song_lengths(self.song_lengths)

    def replace(self, **fields) -> "SidHeader":
        """A copy with ``fields`` changed and every other field kept
        (:func:`dataclasses.replace`); :meth:`to_bytes` serialises it."""
        return dataclasses.replace(self, **fields)

    def to_bytes(self) -> bytes:
        """Serialise this header back to its container bytes (inverse of parse).

        Produces a ``data_offset``-length header (at least a v2 header) whose
        fields re-parse to equal values via :func:`parse_sid_header`; a v5 file's
        song-length table (:meth:`song_length_bytes`) follows the payload.
        """
        size = max(_V2_HEADER_LEN, self.data_offset)
        return _pack_header(
            magic=self.magic,
            version=self.version,
            data_offset=size,
            load=self.load_address,
            init=self.init_address,
            play=self.play_address,
            songs=self.songs,
            start_song=self.start_song,
            name=self.name,
            author=self.author,
            released=self.released,
            flags=self.flags,
            second_sid=self.second_sid,
            third_sid=self.third_sid,
            speed=self.speed,
        )


def parse_sid_header(data: bytes) -> SidHeader:
    """Decode the PSID/RSID container header at the start of ``data``.

    Raises :class:`SidFormatError` if the magic is neither ``PSID`` nor ``RSID``
    or the header is truncated. When the header ``loadAddress`` field is ``0``
    the real load address is read from the first little-endian word of the data
    area (and :attr:`SidHeader.data_start` skips it).
    """
    if len(data) < _START_SONG_POS + 2:
        raise SidFormatError("input is too short to contain a SID header")
    magic = bytes(data[_MAGIC_POS : _MAGIC_POS + 4])
    if magic not in (PSID_MAGIC, RSID_MAGIC):
        raise SidFormatError(
            "not a SID file (expected 'PSID' or 'RSID' magic at offset 0, "
            f"found {magic!r})"
        )
    version = _u16be(data, _VERSION_POS)
    data_offset = _u16be(data, _DATA_OFFSET_POS)
    load_address = _u16be(data, _LOAD_ADDRESS_POS)
    init_address = _u16be(data, _INIT_ADDRESS_POS)
    play_address = _u16be(data, _PLAY_ADDRESS_POS)
    songs = _u16be(data, _SONGS_POS)
    start_song = _u16be(data, _START_SONG_POS)
    speed = int.from_bytes(data[_SPEED_POS : _SPEED_POS + 4], "big")
    meta = decode_v5_metadata(data[_NAME_POS : _NAME_POS + _META_LEN])
    if version < 5 or meta is None:
        meta = tuple(
            _decode_str(data[pos : pos + _STR_LEN])
            for pos in (_NAME_POS, _AUTHOR_POS, _RELEASED_POS)
        )
    name, author, released = meta
    flags = (
        _u16be(data, _FLAGS_POS) if version >= 2 and len(data) >= _FLAGS_POS + 2 else 0
    )
    second_sid = data[_SECOND_SID_POS] if len(data) > _SECOND_SID_POS else 0
    third_sid = data[_THIRD_SID_POS] if len(data) > _THIRD_SID_POS else 0

    if load_address == 0:
        if data_offset + 2 > len(data):
            raise SidFormatError("SID dataOffset points past the end of the file")
        real_load = data[data_offset] | (data[data_offset + 1] << 8)
        data_start = data_offset + 2
    else:
        if data_offset > len(data):
            raise SidFormatError("SID dataOffset points past the end of the file")
        real_load = load_address
        data_start = data_offset

    song_lengths = ()
    if version >= 5:
        _check_v5(flags, second_sid, third_sid)
        if flags & FLAG_SONG_LENGTHS:
            table = len(data) - _SONG_LENGTH_SIZE * songs
            if table < data_start:
                raise SidFormatError("song-length table overlaps the SID header")
            song_lengths = decode_song_lengths(data[table:])

    return SidHeader(
        magic=magic,
        version=version,
        data_offset=data_offset,
        load_address=load_address,
        init_address=init_address,
        play_address=play_address,
        songs=songs,
        start_song=start_song,
        name=name,
        author=author,
        released=released,
        flags=flags,
        second_sid=second_sid,
        third_sid=third_sid,
        real_load_address=real_load,
        data_start=data_start,
        speed=speed,
        song_lengths=song_lengths,
    )


def _v5_layout(config: int, start: int) -> tuple:
    count = config & 0xF
    if count < 2:
        return (mm.SID_BASE,)
    return v5_sid_addresses(config >> 4, start)[:count]


def _check_v5(flags: int, config: int, start: int) -> None:
    count = config & 0xF
    if count < 2:
        return
    addrs = _v5_layout(config, start)
    if len(addrs) < count:
        raise SidFormatError(
            f"v5 header asks for {count} SIDs; its address configuration "
            f"places {len(addrs)}"
        )
    if flags & FLAG_FM_OPL and any(a >= mm.IO2_BASE for a in addrs):
        raise SidFormatError("v5 multi-SID layout maps a SID into the FM OPL page")


def _pack_u16be(buf: bytearray, pos: int, value: int) -> None:
    buf[pos] = (value >> 8) & 0xFF
    buf[pos + 1] = value & 0xFF


def _pack_header(
    *,
    magic: bytes,
    version: int,
    data_offset: int,
    load: int,
    init: int,
    play: int,
    songs: int,
    start_song: int,
    name: str,
    author: str,
    released: str,
    flags: int,
    second_sid: int = 0,
    third_sid: int = 0,
    speed: int = 0,
) -> bytes:
    if magic not in (PSID_MAGIC, RSID_MAGIC):
        raise SidFormatError(f"container magic must be PSID or RSID, got {magic!r}")
    hdr = bytearray(data_offset)
    hdr[_MAGIC_POS : _MAGIC_POS + 4] = magic
    _pack_u16be(hdr, _VERSION_POS, version)
    _pack_u16be(hdr, _DATA_OFFSET_POS, data_offset)
    _pack_u16be(hdr, _LOAD_ADDRESS_POS, load)
    _pack_u16be(hdr, _INIT_ADDRESS_POS, init)
    _pack_u16be(hdr, _PLAY_ADDRESS_POS, play)
    _pack_u16be(hdr, _SONGS_POS, songs)
    _pack_u16be(hdr, _START_SONG_POS, start_song)
    hdr[_SPEED_POS : _SPEED_POS + 4] = speed.to_bytes(4, "big")
    if version >= 5:
        hdr[_NAME_POS : _NAME_POS + _META_LEN] = encode_v5_metadata(
            name, author, released
        )
    else:
        hdr[_NAME_POS : _NAME_POS + _STR_LEN] = encode_cstr(name, _STR_LEN)
        hdr[_AUTHOR_POS : _AUTHOR_POS + _STR_LEN] = encode_cstr(author, _STR_LEN)
        hdr[_RELEASED_POS : _RELEASED_POS + _STR_LEN] = encode_cstr(released, _STR_LEN)
    if version >= 2:
        _pack_u16be(hdr, _FLAGS_POS, flags)
    if version >= 3:
        if len(hdr) > _SECOND_SID_POS:
            hdr[_SECOND_SID_POS] = second_sid & 0xFF
        if len(hdr) > _THIRD_SID_POS:
            hdr[_THIRD_SID_POS] = third_sid & 0xFF
    return bytes(hdr)


def write_psid(
    *,
    load: int,
    init: int,
    play: int,
    image: bytes,
    name: str = "",
    author: str = "",
    released: str = "",
    songs: int = 1,
    start_song: int = 1,
    flags: int = 0,
    version: int = 2,
    kind: str = "PSID",
    speed: int = 0,
    embed_load: bool = False,
    second_sid: int = 0,
    third_sid: int = 0,
    song_lengths=None,
) -> bytes:
    """Assemble a PSID/RSID v2 container (the inverse of :func:`parse_sid_header`).

    ``kind`` selects the container magic (``"PSID"`` or ``"RSID"``). The load
    address is written to the header ``loadAddress`` field and ``image`` follows
    the header directly. With ``embed_load=True`` the HVSC "load lives in the
    body" form is written instead: the header ``loadAddress`` field is zero and
    ``image`` (a bare image, load word excluded) is preceded by the load address
    as a little-endian word -- exactly what :func:`parse_sid_header` resolves
    via ``real_load_address`` / ``data_start``. In both modes
    ``parse_sid_header(write_psid(...))`` reproduces the ``load``/``init``/
    ``play``/metadata inputs.

    ``second_sid`` / ``third_sid`` are the raw ``+7A`` / ``+7B`` bytes (v5:
    :func:`pack_multi_sid_config`). ``song_lengths`` (milliseconds, one per
    song; v5 only) sets ``flags`` bit 10 and appends the song-length table.
    """
    trailer = b""
    if song_lengths is not None:
        if version < 5 or len(song_lengths) != songs:
            raise SidFormatError(
                "song lengths need a v5 header and one length per song"
            )
        trailer = encode_song_lengths(song_lengths)
        flags |= FLAG_SONG_LENGTHS
    magic = kind.encode("ascii") if isinstance(kind, str) else bytes(kind)
    if embed_load:
        image = struct.pack("<H", load & 0xFFFF) + bytes(image)
        load = 0
    header = _pack_header(
        magic=magic,
        version=version,
        data_offset=_V2_HEADER_LEN,
        load=load,
        init=init,
        play=play,
        songs=songs,
        start_song=start_song,
        name=name,
        author=author,
        released=released,
        flags=flags,
        second_sid=second_sid,
        third_sid=third_sid,
        speed=speed,
    )
    data = header + bytes(image) + trailer
    parse_sid_header(data)
    return data
