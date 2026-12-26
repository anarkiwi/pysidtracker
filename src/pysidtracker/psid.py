"""A PSID tune under sidplayfp's driver as jennings' proofs see it: play's state and machine,
and the RAM and driver tail vagrant-moses' machine boots a tune with.

The PSID environment (header, driver, SID models and addresses) is :mod:`.irqhost`'s
``InterruptHost`` on vagrant-moses' machine; the devices need its native core (docs/psid.md).
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

from jennings import machine as jmachine
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from vagrant_moses import machine as vm
from vagrant_moses import memmap as mm
from vagrant_moses.c64 import poweron_ram
from vagrant_moses.devices import Device
from vagrant_moses.roms import RomFetchError, poweron_writes
from vagrant_moses import sidhost

from . import irqhost, poweron
from .image import SidImage

#: The cycles :func:`psid_states` and :func:`psid_play_p` give a song to reach play twice.
BUDGET = 2_000_000

#: The least ``max_cycles`` of a proof the devices here are exact under.
MAX_CYCLES = 2_000_000

#: The calls :func:`psid_entry_regs` checks, and the cycles after which play that has not
#: been entered again (or init that has not returned) never is.
ENTRY_CALLS = 3000
CALL_CYCLES = 10_000_000

#: Where the interrupted PC lies above S at play's entry: past the driver's return address
#: and bank, and the Y, X, A and P the interrupt saved.
INTERRUPTED = (8, 9)

#: Bytes a page holds; sidplayfp relocates its driver into one page of its own.
PAGE = 0x100

Log = List[Tuple[int, int, int, bool, int]]


def _driver(image) -> Tuple[bytes, Dict[str, int], int]:
    """``(code, labels, base)`` of sidplayfp's PSID driver as :mod:`.irqhost` places it."""
    return sidhost.driver(image.header, image.end - image.load)


def driver_span(image) -> range:
    """The addresses of sidplayfp's PSID driver as :mod:`.irqhost` places it for ``image``: the
    start of the page sidplayfp reserves for it (the header's relocation page, else the first
    page clear of the tune and BASIC ROM), which the tune is not to use."""
    code, _, base = _driver(image)
    return range(base, base + len(code))


def driver_free(image) -> range:
    """The rest of the driver's page after :func:`driver_span`: reserved for the driver,
    written by neither the driver nor the tune (an entry stub's place)."""
    span = driver_span(image)
    return range(span.stop, span.start + PAGE)


#: The driver's device reads between play's return and its next call, at ``irqret`` - 3
#: and ``irqret``: ``DEC $D019`` (its value goes back to the VIC) and ``LDA $DC0D``, whose
#: value goes to A and the flags, which the next ``PLA`` overwrites unread.
_QUIET = ((-3, bytes((0xCE, 0x19, 0xD0))), (0, bytes((0xAD, 0x0D, 0xDC, 0x68))))


def driver_quiet(image) -> List[int]:
    """The driver's instructions whose device reads reach neither memory nor play's
    registers (``Machine.device(quiet=)``), checked against the driver's code."""
    code, labels, base = _driver(image)
    out = []
    for dt, want in _QUIET:
        at = labels["irqret"] + dt
        if code[at - base : at - base + len(want)] != want:
            raise ValueError(f"the driver's code at ${at:04X} is not {want.hex()}")
        out.append(at)
    return out


def reference(image, song: int, calls: int, budget: int) -> Tuple[Dict, Log, range]:
    """The Python machine playing ``image``'s song ``song`` (0-based) under the driver until
    play, entered by the driver's ``JSR``, has returned ``calls + 1`` times or ``budget``
    cycles have passed.

    Returns:
        ``(run, log, driver)``: ``run`` holds play's ``entries`` and ``returns`` cycles,
        ``entry_regs`` (A, X, Y, P at each entry), ``ret_pc`` (where play returns into the
        driver), and ``ram`` and ``regs`` (A, X, Y, SP, P) at the first entry; ``log`` is
        every I/O access as ``(cycle, addr, value, write, pc)``; ``driver`` is
        :func:`driver_span`.
    """
    play, driver = image.header.play_address, driver_span(image)
    call = driver_call(image)
    hops = {call, _driver(image)[1]["play"]}
    run: Dict = {"entries": [], "entry_regs": [], "returns": [], "ret_pc": None}
    inside, last = [False], [None]
    log: Log = []

    def trap(machine):
        machine.watch = frozenset(driver) | {play}
        mpu = machine.mpu
        was, last[0] = last[0], mpu.pc
        if mpu.pc == play and was in hops:
            if not run["entries"]:
                run["ram"] = bytes(machine.ram)
                run["regs"] = (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p)
            run["entries"].append(machine.t)
            run["entry_regs"].append((mpu.a, mpu.x, mpu.y, mpu.p))
            inside[0] = True
        elif inside[0] and mpu.pc in driver:
            inside[0] = False
            run["returns"].append(machine.t)
            run["ret_pc"] = run["ret_pc"] or mpu.pc
            machine.stop = len(run["returns"]) > calls
        return False

    host = irqhost.InterruptHost(image, song, trap=trap, backend="python")
    m = host.machine
    m.on_io = lambda a, v, w: log.append((m.sched.now >> 1, a, v, w, m.op_pc))
    while len(run["returns"]) <= calls and m.t < budget and not m.jammed:
        m.stop = False
        m.run(min(budget, m.t + 200_000))
    return run, log, driver


def driven(image, song: int, run: Dict, max_cycles: int = MAX_CYCLES):
    """The ``jennings.device.v1`` capsule of the native machine's I/O chips at play's first
    entry of ``run`` (:func:`reference`), its CPU running the driver between calls, exact
    under proofs whose ``max_cycles`` is at least ``max_cycles``."""
    if not vm.NATIVE:
        raise ImportError("pysidtracker.psid needs vagrant-moses' native core")
    host = irqhost.InterruptHost(image, song)
    host.machine.run(run["entries"][0])
    play = image.header.play_address
    return host.machine.device(
        driver=(run["ret_pc"], play, run["regs"]),
        quiet=driver_quiet(image),
        max_cycles=max_cycles,
    )


def _run(psid: bytes, song: int):
    """``(image, run)`` of ``psid``'s song ``song`` to play's second entry."""
    image = SidImage.from_bytes(psid)
    run, _, _ = reference(image, song, 1, BUDGET)
    if len(run["entries"]) < 2:
        raise ValueError("play was entered fewer than twice")
    return image, run


_RUNS: Dict = {}


def _first_song(psid: bytes):
    """:func:`_run` of the first song, the last tune's kept for the next call."""
    key = hashlib.sha256(psid).digest()
    if key not in _RUNS:
        _RUNS.clear()
        _RUNS[key] = _run(psid, 0)
    return _RUNS[key]


def psid_states(psid: bytes):
    """``(play, [mpu])``: a ``NativeMPU`` with the PSID's first song's RAM and registers at
    play's first entry, the state :func:`psid_machine`'s devices belong to (its stack
    pointer keeps play's frame below the driver's): a proof's start states.
    """
    image, run = _first_song(psid)
    mpu = MPU(memory=NativeMemory(bytes(run["ram"])))
    mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p = run["regs"]
    return image.header.play_address, [mpu]


def psid_machine(psid: bytes, play: int, max_cycles: int = MAX_CYCLES):
    """A ``jennings.machine.Machine`` of the PSID's first song after init: the device of
    :func:`driven`, whose ``next_entry`` schedules every call, exact under proofs whose
    ``max_cycles`` is at least ``max_cycles``: a proof's machine.
    """
    image, run = _first_song(psid)
    if image.header.play_address != play:
        raise ValueError("play is not the header's play address")
    entries = run["entries"]
    return jmachine.Machine(
        [driven(image, 0, run, max_cycles)], [entries[1] - entries[0]], entries[0]
    )


def driver_call(image) -> int:
    """The address of the driver's ``JSR play`` (in ``irqjob``), checked against its code."""
    code, labels, base = _driver(image)
    at = labels["irqjob"] + 10
    if code[at - base] != 0x20:
        raise ValueError(f"the driver's code at ${at:04X} is not JSR")
    return at


def entry_run(image, song: int, calls: int):
    """The native machine playing ``image``'s song ``song`` (0-based) under the driver until
    the driver's ``JSR play`` has entered play ``calls`` times: ``([(a, x, y, p)] at each
    of those entries, machine)``. Other fetches at play (the tune's own) are not counted, nor
    entries whose interrupt came in init or play, not in the driver's idle loop. It stops where
    :data:`CALL_CYCLES` pass without one.
    """
    if not vm.NATIVE:
        raise ImportError("pysidtracker.psid needs vagrant-moses' native core")
    call, play = driver_call(image), image.header.play_address
    idle = _driver(image)[1]["idle"].to_bytes(2, "little")
    host = irqhost.InterruptHost(image, song)
    m = host.machine
    regs: List[Tuple[int, int, int, int]] = []
    called = [False]

    def trap(machine):
        mpu = machine.mpu
        was, called[0] = called[0], mpu.pc == call
        if mpu.pc != play or not was:
            return False
        if bytes(machine.ram[0x100 + (mpu.sp + i & 0xFF)] for i in INTERRUPTED) != idle:
            return False
        regs.append((mpu.a, mpu.x, mpu.y, mpu.p))
        machine.stop = len(regs) >= calls
        return False

    m.set_trap(trap, {call, play})
    entered, limit = 0, m.t + CALL_CYCLES
    while len(regs) < calls and m.t < limit and not m.jammed:
        m.stop = False
        m.run(min(limit, m.t + 1_000_000))
        if len(regs) > entered:
            entered, limit = len(regs), m.t + CALL_CYCLES
    return regs, m


def psid_entry_regs(psid: bytes, song: int, calls: int = ENTRY_CALLS):
    """``(a, x, y, p)`` the driver enters play with on song ``song`` (0-based), P as the
    6510's status reads (B and the unused bit set), checked equal at each of the first
    ``calls`` entries; a ValueError names the values where they vary or play stops."""
    image = SidImage.from_bytes(psid)
    regs, _ = entry_run(image, song, calls)
    if len(regs) < calls:
        raise ValueError(f"song {song} entered play {len(regs)} times, not {calls}")
    distinct = sorted(set(regs))
    if len(distinct) > 1:
        names = ", ".join("A=%02X X=%02X Y=%02X P=%02X" % r for r in distinct[:8])
        raise ValueError(
            f"song {song}'s entry registers vary over {calls} calls: {names}"
        )
    return regs[0]


def psid_init_regs(psid: bytes, song: int):
    """``(a, x, y, p)`` the driver enters init with on song ``song`` (0-based), P as the
    6510's status reads (B and the unused bit set); a ValueError where it does not."""
    if not vm.NATIVE:
        raise ImportError("pysidtracker.psid needs vagrant-moses' native core")
    image = SidImage.from_bytes(psid)
    m = irqhost.InterruptHost(image, song).machine
    regs: List[Tuple[int, int, int, int]] = []

    def trap(machine):
        mpu = machine.mpu
        regs.append((mpu.a, mpu.x, mpu.y, mpu.p))
        machine.stop = True
        return False

    m.set_trap(trap, {image.header.init_address or image.load})
    m.run(m.t + BUDGET)
    if not regs:
        raise ValueError(f"song {song} never entered init")
    return regs[0]


def psid_play_p(psid: bytes, song: int) -> int:
    """The P the driver enters play with on song ``song`` (0-based), as the 6510's status
    reads (B and the unused bit set): the driven device's ``entry_regs`` at its second
    entry. A lift's ``CGEN_PLAY_P``."""
    image, run = _run(psid, song)
    inst = Device(driven(image, song, run)).instance()
    inst.enter(run["entries"][0])
    inst.leave(run["returns"][0], bytearray(run["ram"]))
    entry = inst.next_entry(run["returns"][0])
    inst.enter(entry)
    return inst.entry_regs(entry)[3]


#: Tune kinds :func:`psid_boot_image` boots: a PSID, an RSID, an RSID with the C64 BASIC flag.
PSID_KINDS = ("PSID", "RSID", "BASIC")
#: The KERNAL IRQ's exit (acknowledge CIA 1, restore A/X/Y, RTI): ``psiddrv.a65``'s
#: ``irqret``, where sidplayfp points CINV for an RSID without the BASIC flag or a PSID.
PSID_IRQ_EXIT = 0xEA7E
#: The ROM-less KERNAL's reset entry, a JAM (``KernalRomBank::set``): ``psiddrv.a65``'s
#: ``exception``, where sidplayfp points a PSID's BRK (CBINV) and NMI (NMINV) vectors.
PSID_JAM = 0xFCE2


def _kind(kind):
    if kind not in PSID_KINDS:
        raise ValueError(f"unknown tune kind {kind!r} (known: {', '.join(PSID_KINDS)})")
    return kind != "PSID"


def psid_driver_tail(kind, init, sentinel):
    """``(code, returns)``: the driver code ending at ``sentinel`` and where init returns.

    A host that traps at ``sentinel`` runs this in place of ``psiddrv.a65``'s own code,
    cycle for cycle. An RSID's init returns to ``lda``/``beq idle``; a PSID's enters at the
    code's start by ``sei``/``jmp init`` and returns to ``lda``/``beq``/``lda``/``beq run``/``cli``.
    """
    s = sentinel
    if _kind(kind):
        return bytes([0xAD, *(s - 1).to_bytes(2, "little"), 0xF0, 0x00]), s - 5
    tail = bytes([0xAD, *(s - 11).to_bytes(2, "little"), 0xF0, 0x00])
    tail += bytes([0xAD, *(s - 2).to_bytes(2, "little"), 0xF0, 0x00, 0x58])
    return bytes([0x78, 0x4C, *init.to_bytes(2, "little")]) + tail, s - len(tail)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def psid_boot_image(kind, load, end, init, ntsc=False, image=None, sentinel=None):
    """The C64 RAM a tune's ``init`` starts on under sidplayfp, as a ``bytearray``.

    ``image`` (default the power-on RAM) under :mod:`.irqhost`'s driver clear, for an RSID
    (``kind`` ``"RSID"`` or ``"BASIC"``) the booted KERNAL's RAM, the PAL/NTSC flag, the
    KERNAL vectors of ``kind`` and :func:`.poweron.place_tune`'s placement of ``image[load:end]``.
    With a ``sentinel``, :func:`psid_driver_tail` of ``kind`` and ``init`` ends at it.

    Raises:
      ValueError: ``kind`` is not one of :data:`PSID_KINDS`.
      vagrant_moses.roms.RomFetchError: an RSID's booted-KERNAL RAM is unavailable.
    """
    rsid = _kind(kind)
    src = poweron_ram() if image is None else image
    img = bytearray(src)
    img[: poweron.PSID_DRIVER_CLEARED] = bytes(poweron.PSID_DRIVER_CLEARED)
    if rsid:
        runs = poweron_writes()
        if runs is None:
            raise RomFetchError("poweron: unavailable (offline, not cached)")
        for addr, data in runs:
            img[addr : addr + len(data)] = data
    img[mm.PALNTS] = 0 if ntsc else 1
    vectors = {"BASIC": (), "RSID": (PSID_IRQ_EXIT,)}.get(
        kind, (PSID_IRQ_EXIT, PSID_JAM, PSID_JAM)
    )
    vec = b"".join(v.to_bytes(2, "little") for v in vectors)
    img[mm.RAM_IRQ_VECTOR_LO : mm.RAM_IRQ_VECTOR_LO + len(vec)] = vec
    poweron.place_tune(img, load, src[load:end])
    if sentinel is not None:
        code = psid_driver_tail(kind, init, sentinel)[0]
        img[sentinel - len(code) : sentinel] = code
    return img


__all__ = [
    "PSID_IRQ_EXIT",
    "PSID_JAM",
    "PSID_KINDS",
    "psid_boot_image",
    "psid_driver_tail",
    "driven",
    "driver_free",
    "driver_quiet",
    "driver_span",
    "driver_call",
    "entry_run",
    "psid_entry_regs",
    "psid_init_regs",
    "psid_machine",
    "psid_play_p",
    "psid_states",
    "reference",
]
