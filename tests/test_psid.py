"""pysidtracker.psid: a synthetic PSID under sidplayfp's driver, its state, machine and P."""

from __future__ import annotations

import struct

import pytest

from vagrant_moses import machine as vm
from vagrant_moses.devices import Device

from pysidtracker import psid as P
from pysidtracker.image import SidImage


@pytest.fixture(autouse=True)
def _native_only(backend):
    """The driven devices are the native machine's."""
    if not vm.NATIVE:
        pytest.skip(f"needs vagrant-moses' native core, not the {backend} backend")


LOAD = 0x1000
INIT = bytes([0xA9, 0x00, 0x85, 0xFB, 0x60])
PLAY = bytes([0xAD, 0x12, 0xD0, 0x8D, 0x20, 0xD0, 0xE6, 0xFB, 0x60])


def _psid(songs=1, play_code=PLAY, load=LOAD, version=2, page=0, init=INIT):
    """A PSID whose init clears ``$FB`` and whose play reads ``$D012`` into ``$D020``;
    ``page`` is the v2 header's relocation page."""
    head = bytearray(0x7C if version > 1 else 0x76)
    head[0:4] = b"PSID"
    play = load + len(init)
    struct.pack_into(
        ">HHHHHHHI", head, 4, version, len(head), 0, load, play, songs, 1, 0
    )
    if version > 1:
        head[0x78], head[0x79] = page, 1 if page else 0
    return bytes(head) + struct.pack("<H", load) + init + play_code


@pytest.fixture(scope="module")
def tune():
    data = _psid()
    image = SidImage.from_bytes(data)
    run, log, driver = P.reference(image, 0, 20, 2_000_000)
    return data, image, run, log, driver


def _replays(image, run, log, driver):
    """The driven device replays the machine's reads, entries and returns."""
    entries, returns = run["entries"], run["returns"]
    inst = Device(P.driven(image, 0, run)).instance()
    mem = bytearray(run["ram"])
    rows = sorted((c, a, v, w) for c, a, v, w, pc in log if pc not in driver)
    for k in range(len(returns) - 1):
        inst.enter(entries[k])
        assert inst.entry_regs(entries[k]) == run["entry_regs"][k]
        for c, a, v, w in rows:
            if entries[k] <= c < returns[k]:
                if w:
                    inst.write(a, v, c)
                else:
                    assert inst.read(a, c) == v
        inst.leave(returns[k], mem)
        assert inst.next_entry(returns[k]) == entries[k + 1]


def test_states_machine_and_play_p(tune):
    data, image, run, log, driver = tune
    assert len(run["returns"]) == 21 and len(run["entries"]) >= 21
    assert run["ret_pc"] in driver and image.header.play_address not in driver
    reads = [a for _, a, _, w, pc in log if not w and pc not in driver]
    assert reads and set(reads) == {0xD012}
    _replays(image, run, log, driver)
    play, states = P.psid_states(data)
    assert play == image.header.play_address and len(states) == 1
    mpu = states[0]
    assert (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p) == run["regs"]
    machine = P.psid_machine(data, play)
    assert machine.entry == run["entries"][0]
    sp = mpu.sp
    for _ in range(2):
        mpu.run_to_rts(play, 0, 2_000_000)
    assert mpu.sp == sp and mpu.pc == 2 and isinstance(machine.volatile(), list)
    assert P.psid_play_p(data, 0) == run["entry_regs"][1][3]
    with pytest.raises(ValueError):
        P.psid_machine(data, play + 1)


def test_missing_native_core_is_named(monkeypatch, tune):
    _, image, run, _, _ = tune
    monkeypatch.setattr(vm, "NATIVE", False)
    with pytest.raises(ImportError, match="native"):
        P.driven(image, 0, run)


def test_a_tune_that_never_plays_is_refused():
    data = bytearray(_psid())
    struct.pack_into(">H", data, 0x0C, 0)
    with pytest.raises(ValueError):
        P._run(bytes(data), 0)  # pylint: disable=protected-access


#: Play that adds one to the X the driver's RTI restores, so each call enters with X + 1.
DRIFT = bytes([0xBA, 0xFE, 0x05, 0x01, 0x60])


def test_entry_regs_are_checked_constant(tune):
    data, _, run, _, _ = tune
    assert P.psid_entry_regs(data, 0, calls=200) == run["entry_regs"][1]
    with pytest.raises(ValueError, match="vary"):
        P.psid_entry_regs(_psid(play_code=DRIFT), 0, calls=50)
    never = bytearray(data)
    struct.pack_into(">H", never, 0x0C, 0)
    with pytest.raises(ValueError, match="entered play"):
        P.psid_entry_regs(bytes(never), 0, calls=5)
    play = LOAD + 9
    init = bytes([0xA2, 0x55, 0x20, play & 0xFF, play >> 8, 0xA2, 0x00, 0x60, 0xEA])
    inits_play = _psid(init=init)
    regs = P.psid_entry_regs(inits_play, 0, calls=20)
    assert regs[1] == 0 and P.psid_states(inits_play)[1][0].x == 0


def test_entry_regs_leave_out_a_call_interrupting_play():
    """Play that lets the driver's interrupt in is entered from its own code with its own
    registers; the calls from the driver's loop are all alike."""
    # inc $fb: lda $fb: cmp #5: bne out: ldx #$40: cli: ldy #0: wait $10000 turns: out: rts
    play = bytes.fromhex("e6fba5fbc905d00ea2 40 58 a000 a900 88d0fd e9 01 d0f9 60")
    data = _psid(play_code=play)
    regs, machine = P.entry_run(SidImage.from_bytes(data), 0, 20)
    assert machine.ram[0xFB] > len(regs) == 20 and len(set(regs)) == 1
    assert P.psid_entry_regs(data, 0, calls=20) == regs[0]


def test_driver_page_leaves_room_for_a_stub():
    for load, version, page, base in (
        (0x1000, 2, 0, 0x0400),
        (0x0400, 1, 0, 0x0500),
        (0x1000, 2, 0xC0, 0xC000),
    ):
        _check_driver_page(load, version, page, base)


def _check_driver_page(load, version, page, base):
    """The driver's page and its free tail for one header, kept by every call."""
    data = _psid(load=load, version=version, page=page)
    image = SidImage.from_bytes(data)
    span, free = P.driver_span(image), P.driver_free(image)
    assert span.start == base and free.start == span.stop and free.stop == base + 0x100
    assert len(free) >= 13
    _, first = P.entry_run(image, 0, 1)
    regs, m = P.entry_run(image, 0, 50)
    assert len(regs) == 50
    assert m.ram[span.start : free.stop] == first.ram[span.start : free.stop]


def test_init_registers_are_the_ones_init_sees():
    """Init that stores its registers finds the ones the machine reports; a tune the machine
    never enters init of is refused."""
    init = bytes.fromhex("85f8 86f9 84fa 08 68 85fb 60")
    data = _psid(songs=2, init=init, play_code=bytes([0x60]))
    for song in (0, 1):
        a, x, y, p = P.psid_init_regs(data, song)
        _, machine = P.entry_run(SidImage.from_bytes(data), song, 1)
        assert a == song and tuple(machine.ram[0xF8:0xFC]) == (a, x, y, p | 0x30)


def test_play_slower_than_its_calls_is_still_entered():
    """The cycles allowed are between two entries of play, not shared by them all."""
    # ldx #0: wait 256 * 1280 cycles: rts
    slow = _psid(play_code=bytes.fromhex("a200 a000 88 d0fd ca d0f8 60"))
    regs, _ = P.entry_run(SidImage.from_bytes(slow), 0, 6)
    assert len(regs) == 6
