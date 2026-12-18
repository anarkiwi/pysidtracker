"""The SID half of the flat jennings host every init/replay path runs on.

The machine half (banked bus, raster reads, :func:`run_to_rts`) is
:mod:`vagrant_moses.cpu`; :func:`wire_mpu` adds a pylibresidfp chip answering the SID's
readable registers, and :func:`observe_data_access` hooks the engine. :data:`NATIVE`
picks the engine: jennings' native core, or cloudchaymber's P-Code MPU as the reference.
"""

from __future__ import annotations

import weakref
from array import array
from typing import Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
from jennings.devices.mpu6502 import Breakpoints
from vagrant_moses import memmap as mm
from vagrant_moses.bus import Bus
from vagrant_moses.cpu import access_cycle, flat_mpu, run_to_rts
from vagrant_moses.sidorder import REGS

from .errors import EmulatorUnavailable, SidError
from .registers import is_sid_reg

# osc3/env3 depend only on voice 3 and its sync/ring source, voice 2.
_CHIP_INPUTS = range(0x07, 0x15)
_CHIP_OUTPUTS = (0x1B, 0x1C)
# The SID decodes only A0-A4, so its registers repeat every $20 through $D7FF.
_SID_MIRRORS = range(mm.SID_BASE, mm.SID_BASE + 0x400)
_SID_MASK = 0x1F

#: :func:`wire_mpu`'s engine when not given: True for jennings' native core, False for
#: cloudchaymber's P-Code MPU stepped from Python (the reference the native paths match).
NATIVE = True


class SidReads:
    """A reSIDfp chip answering osc3/env3 reads at the cycle the CPU makes them.

    Register writes are queued and the chip is clocked through them only when a
    read needs it, so a tune that never reads the chip costs nothing.
    """

    def __init__(self, model: str = "6581"):
        from pylibresidfp import SID

        self._sid = SID(model, clock_hz=mm.PAL.clock_hz, sampling_hz=8000.0)
        self.queue = array("Q")

    def _drain(self, cycle: int) -> Tuple[np.ndarray, int]:
        """The queued writes as monotone absolute cycles, and the cycle to run to."""
        words = np.frombuffer(self.queue, dtype=np.uint64).astype(np.int64)
        cycles = np.maximum.accumulate(np.maximum(words >> 16, self._sid.cycle))
        del self.queue[:]
        writes = np.column_stack([cycles, (words >> 8) & 0xFF, words & 0xFF])
        return writes, max(cycle, self._sid.cycle, *cycles[-1:])

    def write(self, cycle: int, register: int, value: int) -> None:
        """Queue a write to SID ``register`` (offset) at CPU ``cycle``."""
        self.queue.append(cycle << 16 | register << 8 | value)

    def flush(self, cycle: int) -> None:
        """Clock the chip through every queued write up to CPU ``cycle``."""
        self._sid.run(*self._drain(cycle))

    def pending(self) -> int:
        """Writes queued since the last read or flush."""
        return len(self.queue)

    def read(self, cycle: int, register: int) -> int:
        """The chip's value of ``register`` (offset) at CPU ``cycle``."""
        writes, until = self._drain(cycle)
        return self._sid.serve(writes, until, register)


_WIRED_VM: Dict[type, type] = {}


def _engine_slots(engine: type) -> Tuple[str, ...]:
    """Every state slot ``engine`` and its bases declare, so a rewired engine keeps them all."""
    return tuple(
        dict.fromkeys(
            slot
            for klass in engine.__mro__
            for slot in getattr(klass, "__slots__", ())
            if slot not in ("_on_read", "_on_write")
        )
    )


def _observed_vm_class(engine: type) -> type:
    """A subclass whose pcode ``rd``/``wr`` also notify per-instance callbacks."""

    def read(self, address, size):
        value = engine._rd(self, address, size)
        if self._on_read is not None:
            for offset in range(size):
                self._on_read((address + offset) & 0xFFFF)
        return value

    def write(self, address, value, size):
        engine._wr(self, address, value, size)
        if self._on_write is not None:
            for offset in range(size):
                self._on_write(
                    (address + offset) & 0xFFFF, (value >> (8 * offset)) & 0xFF
                )

    return type(
        "ObservedPcodeVM",
        (engine,),
        {"_rd": read, "_wr": write, "__slots__": ("_on_read", "_on_write")},
    )


def observe_data_access(
    mpu,
    on_read: Optional[Callable[[int], None]] = None,
    on_write: Optional[Callable[[int, int], None]] = None,
    reads=None,
    writes=None,
) -> None:
    """Route the engine's data loads and stores to callbacks.

    Instruction fetches and interrupt/subroutine stack traffic never reach the
    callbacks. ``on_read(address)`` fires per byte read (value readable from the
    subject); ``on_write(address, value)`` per byte written, masked. ``reads`` and
    ``writes`` optionally limit the callbacks to those address sets. A native MPU
    uses the core's own observer with ``stack=True``, so ``PHA``/``PLA``/``PHP``/``PLP``
    page-1 accesses are reported as the reference MPU's P-Code hook reports them.
    """
    if on_read is None and on_write is None:
        return
    if getattr(mpu, "native", False):
        mpu.memory.observe_data_access(
            on_read, on_write, reads=reads, writes=writes, stack=True
        )
        return
    if reads is not None and on_read is not None:
        reads, read_cb = frozenset(reads), on_read

        def on_read(addr):  # pylint: disable=function-redefined
            if addr in reads:
                read_cb(addr)

    if writes is not None and on_write is not None:
        writes, write_cb = frozenset(writes), on_write

        def on_write(addr, value):  # pylint: disable=function-redefined
            if addr in writes:
                write_cb(addr, value)

    engine = mpu._vm  # pylint: disable=protected-access
    base = type(engine)
    for known_base, wired_cls in _WIRED_VM.items():
        if base is wired_cls or base in wired_cls.__mro__:
            base = known_base
    cls = _WIRED_VM.setdefault(base, _observed_vm_class(base))
    if isinstance(engine, cls):
        wired = engine
    else:
        wired = cls(b"")
        for attr in _engine_slots(type(engine)):
            if hasattr(engine, attr):
                setattr(wired, attr, getattr(engine, attr))
        mpu._vm = wired  # pylint: disable=protected-access
    wired._on_read = on_read  # pylint: disable=protected-access
    wired._on_write = on_write  # pylint: disable=protected-access


_SUBJECTS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def sync_ram(mpu) -> None:
    """Copy a native MPU's RAM back into the buffer it was wired over.

    The native core copies the buffer in and owns the RAM from then on; code that
    reads the buffer after a run calls this first. A no-op on the reference MPU,
    which runs on the buffer itself.
    """
    subject = _SUBJECTS.get(mpu)
    if subject is not None:
        subject[:] = memoryview(mpu.memory)


def unobserve_data_access(mpu) -> None:
    """Remove the callbacks :func:`observe_data_access` installed."""
    if getattr(mpu, "native", False):
        mpu.memory.observe_data_access(None, None)
    elif hasattr(mpu._vm, "_on_read"):  # pylint: disable=protected-access
        mpu._vm._on_read = mpu._vm._on_write = None  # pylint: disable=protected-access


_STACK = 0x0100


def enter(mpu, mem, pc: int, acc: int = 0) -> int:
    """Enter ``pc`` with ``A = acc`` as a ``jsr`` from outside: the stack depth
    its final ``rts`` returns to."""
    depth = mpu.sp
    for byte in (0x00, 0x01):
        mem[_STACK + mpu.sp] = byte
        mpu.sp = (mpu.sp - 1) & 0xFF
    mpu.a, mpu.pc = acc & 0xFF, pc
    return depth


def leave(mpu, mem) -> None:
    """Return from the routine being run as its ``rts`` would."""
    lo, hi = (mem[_STACK + ((mpu.sp + k) & 0xFF)] for k in (1, 2))
    mpu.sp = (mpu.sp + 2) & 0xFF
    mpu.pc = ((hi << 8 | lo) + 1) & 0xFFFF


def call_steps(mpu, mem, pc: int, acc: int, max_cycles: int) -> Iterator[int]:
    """Call ``pc`` with ``A = acc`` as :func:`run_to_rts` does, for the caller to step.

    Yields the PC of each instruction about to run while the routine has not
    returned and ``max_cycles`` have not passed; the caller runs it (``mpu.step()``)
    before asking for the next.
    """
    start_sp = enter(mpu, mem, pc, acc)
    start = mpu.processorCycles
    while mpu.sp < start_sp and mpu.processorCycles - start <= max_cycles:
        yield mpu.pc


def step_to_rts(mpu, mem, pc: int, acc: int, max_cycles: int) -> None:
    """:func:`run_to_rts` stepped from Python, so a ``mpu.step`` hook sees every instruction."""
    for _pc in call_steps(mpu, mem, pc, acc, max_cycles):
        mpu.step()


def run_until(mpu, stop_pcs=(), sp_above=None, max_cycles=None) -> str:
    """Step ``mpu`` until a stop condition holds before an instruction; say which.

    ``"sp"``: SP exceeds ``sp_above``; ``"cycles"``: more than ``max_cycles`` have
    elapsed since the call; ``"pc"``: PC is in ``stop_pcs``; ``"jam"``: a JAM ran (it skips a byte, as ``step`` does).
    A native MPU runs this in its own driver, otherwise the same checks are stepped.
    """
    if getattr(mpu, "native", False):
        return mpu.run_until(
            max_cycles=max_cycles,
            breaks=Breakpoints(stop_pcs) if stop_pcs else None,
            sp_above=sp_above,
        )
    start = mpu.processorCycles
    while True:
        if sp_above is not None and mpu.sp > sp_above:
            return "sp"
        if max_cycles is not None and mpu.processorCycles - start > max_cycles:
            return "cycles"
        if mpu.pc in stop_pcs:
            return "pc"
        mpu.step()


def trace_pcs(mpu, mem, pc: int, acc: int, max_cycles: int, sink: list) -> None:
    """:func:`run_to_rts`, appending the PC of each executed instruction to ``sink``.

    A native MPU records them in its driver and extends ``sink`` once at the end;
    otherwise the PC is appended as each instruction is about to run.
    """
    if getattr(mpu, "native", False):
        sink.extend(np.asarray(mpu.run_to_rts_traced(pc, acc, max_cycles).pc).tolist())
        return
    for at in call_steps(mpu, mem, pc, acc, max_cycles):
        sink.append(at)
        mpu.step()


def live_ram(mpu, subject):
    """The buffer ``mpu`` runs on: its own RAM when native, else ``subject``."""
    return memoryview(mpu.memory) if getattr(mpu, "native", False) else subject


def pcode_mpu(memory):
    """cloudchaymber's P-Code MPU over ``memory``, marked as no native core."""
    from cloudchaymber.vm import PcodeMPU  # pylint: disable=import-outside-toplevel

    mpu = PcodeMPU(memory=memory)
    mpu.native = False
    return mpu


def _reference_mpu(subject, ntsc: bool):
    """:func:`vagrant_moses.cpu.flat_mpu`'s machine on :func:`pcode_mpu`: the banked
    :class:`~vagrant_moses.bus.Bus` behind an observable memory, the raster read from
    the cycle counter."""
    from jennings.memory import (  # pylint: disable=import-outside-toplevel
        ObservableMemory,
    )

    timing = mm.video(ntsc)
    bus = Bus(subject)
    mem = ObservableMemory(subject=bus)
    mpu = pcode_mpu(mem)
    mpu.bus_dummies = False

    def raster(addr):
        if not bus.io:
            return None
        line = mpu.processorCycles // timing.cycles_per_line % timing.lines
        if addr == mm.VIC_RASTER:
            return line & 0xFF
        return subject[mm.VIC_CONTROL_1] & 0x7F | (line >> 8) << 7

    mem.subscribe_to_read((mm.VIC_CONTROL_1, mm.VIC_RASTER), raster)
    return mpu, mem


def wire_mpu(
    subject,
    illegal_opcodes: bool = True,
    sid_model: str = "6581",
    ntsc: bool = False,
    native: Optional[bool] = None,
):  # pylint: disable=unused-argument
    """A jennings MPU over the C64 address-space buffer ``subject``; return ``(mpu, mem)``.

    The machine is :func:`vagrant_moses.cpu.flat_mpu`: ``$00``/``$01``-banked
    sidplayfp ROM-less ROMs and VIC raster reads from the cycle counter. The CPU
    port DDR is seeded to its reset value so ``$01`` banks, and an unset ``$01`` to
    its reset banking (``$37``). SID osc3/env3
    (``$D41B``/``$D41C``) reads come from a ``sid_model`` reSIDfp chip fed the CPU's
    own SID writes (:class:`SidReads`). ``illegal_opcodes`` is kept for API
    compatibility; jennings decodes the NMOS illegals natively regardless.
    ``native`` picks the engine (default :data:`NATIVE`): jennings' native core, which
    owns a copy of ``subject`` that :func:`sync_ram` refreshes, or the P-Code reference
    MPU (:func:`pcode_mpu`), which runs on ``subject`` itself.

    Raises:
      EmulatorUnavailable: jennings (a core dependency) is not installed.
    """
    subject[mm.CPU_DDR] = mm.DDR_DEFAULT
    if not subject[mm.CPU_PORT]:  # a bare buffer: the C64's reset banking
        subject[mm.CPU_PORT] = mm.BANK_DEFAULT
    try:
        if NATIVE if native is None else native:
            mpu, mem = flat_mpu(subject, ntsc=ntsc)
        else:
            mpu, mem = _reference_mpu(subject, ntsc)
    except ImportError as exc:  # pragma: no cover - jennings is a core dependency
        raise EmulatorUnavailable(
            "jennings is required to run a tune: pip install pysidtracker"
        ) from exc
    if mpu.native:
        _SUBJECTS[mpu] = subject
    chip = SidReads(sid_model)

    # The chip answers only while the CPU port maps I/O at $D000-$DFFF; otherwise
    # the access is RAM (or char ROM), exactly as flat_mpu banks it.
    def _on_sidwrite(addr, value):
        reg = addr & _SID_MASK
        if mem.io and reg in _CHIP_INPUTS:
            chip.write(access_cycle(mpu), reg, value)

    def _on_sidread(addr):
        reg = addr & _SID_MASK
        if mem.io and reg in _CHIP_OUTPUTS:
            return chip.read(access_cycle(mpu), reg)
        return None

    mem.subscribe_to_write(_SID_MIRRORS, _on_sidwrite)
    mem.subscribe_to_read(_SID_MIRRORS, _on_sidread)
    return mpu, mem


def run_to_rts_until(mpu, mem, pc: int, acc: int, pcs, max_cycles: int) -> bool:
    """Call ``pc`` with ``A = acc`` like :func:`run_to_rts`, stopping on entering ``pcs``.

    ``pcs`` is a collection of addresses; the check is made before each
    instruction, so the stop is *at* the instruction about to run and a ``pc``
    already in ``pcs`` stops at once. True if one was entered, False if the
    routine returned or ``max_cycles`` ran out first.
    """
    if getattr(mpu, "native", False):
        return mpu.run_to_rts_until(pc, acc, Breakpoints(pcs), max_cycles)
    for at in call_steps(mpu, mem, pc, acc, max_cycles):
        if at in pcs:
            return True
        mpu.step()
    return False


PLAY_CYCLES = 200_000

SidWrite = Union[
    Tuple[int, int],
    Tuple[int, Optional[int], int, int],
    Tuple[int, Optional[int], int, int, int],
]


class SidWriteLog:
    """Each play call's SID writes, ``(register, address read last, pc, value)``.

    ``mirrors`` also logs the ``$20``-mirrored band, else only ``$D400-$D418``;
    ``cycles`` appends the write's cycle from its call's :meth:`start`.
    ``detail=False`` logs shared ``(register, value)`` pairs with no read observer.
    """

    def __init__(
        self, mpu, mirrors: bool = True, detail: bool = True, cycles: bool = False
    ):
        top = mm.SID_BASE + (0x400 if mirrors else REGS)
        self.registers = {
            addr: (addr - mm.SID_BASE) & 0x1F
            for addr in range(mm.SID_BASE, top)
            if is_sid_reg(addr)
        }
        self.calls: List[List[SidWrite]] = []
        self.starts: List[int] = []
        self.pairs: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.mpu, self._last, self.detail, self.cycles = mpu, None, detail, cycles
        reads = detail and not getattr(mpu, "native", False)
        observe_data_access(
            mpu,
            on_read=self._read if reads else None,
            on_write=self._write,
            writes=self.registers,
        )

    def _read(self, addr: int) -> None:
        self._last = addr

    def _write(self, addr: int, value: int) -> None:
        if not self.calls:
            return
        mpu = self.mpu
        if not self.detail:
            w = (self.registers[addr], value)
            self.calls[-1].append(self.pairs.setdefault(w, w))
            return
        if getattr(mpu, "native", False):
            self._last = mpu.memory.last_load
        w = (self.registers[addr], self._last, mpu.pc, value)
        if self.cycles:
            w += (mpu.processorCycles - self.starts[-1],)
        self.calls[-1].append(w)

    def start(self) -> List[SidWrite]:
        """Open a new call's write list and return it."""
        self.starts.append(self.mpu.processorCycles)
        self.calls.append([])
        return self.calls[-1]

    def call(self, mem, play: int, max_cycles: int = PLAY_CYCLES, error=SidError):
        """One :func:`call_play` of ``play`` logged as a new call; its writes."""
        writes = self.start()
        call_play(self.mpu, mem, play, max_cycles, error)
        return writes


def call_play(
    mpu, mem, play: int, max_cycles: int = PLAY_CYCLES, error: type = SidError
) -> None:
    """Run one call of ``play`` (``A = 0``); raise ``error`` if it does not return."""
    depth = mpu.sp
    run_to_rts(mpu, mem, play, 0, max_cycles)
    if mpu.sp < depth:
        raise error("play call did not return")


def set_iomap(mpu, value: int) -> None:
    """Write the C64 ``$01`` bank port on ``mpu``'s bus, remapping the ROM/RAM windows."""
    mpu.memory[1] = value


__all__ = [
    "NATIVE",
    "PLAY_CYCLES",
    "call_steps",
    "enter",
    "leave",
    "SidReads",
    "SidWriteLog",
    "call_play",
    "observe_data_access",
    "pcode_mpu",
    "wire_mpu",
    "run_to_rts",
    "run_to_rts_until",
    "run_until",
    "live_ram",
    "set_iomap",
    "step_to_rts",
    "trace_pcs",
    "sync_ram",
    "unobserve_data_access",
]
