"""Run a tune's real interrupt structure, cycle for cycle, as the sidtrace oracle does.

:class:`InterruptHost` boots sidplayfp's PSID driver and a PSID or RSID on
:class:`vagrant_moses.machine.Machine`, the cycle-exact C64, with reSIDfp chips
as its SID devices and every SID write and interrupt event logged as sidtrace
logs it; see ``docs/irqhost.md`` for what is modelled and how it is validated.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterator, List, Optional, Tuple, Type, Union

from vagrant_moses import memmap as mm
from vagrant_moses import sidhost
from vagrant_moses.sidhost import KERNAL_VIC, SOURCES
from vagrant_moses.machine import Machine, boot_cycle
from vagrant_moses.roms import KERNAL_VECTORS
from vagrant_moses.sidorder import REGS

from . import registers as reg
from .cadence import Cadence, TriggerSource, playroutine_cadence
from .errors import SidParseError
from .image import SidImage
from .oracle import (
    EmuPlayer,
    SidtraceRow,
    _raise_frames,
    nested,
    play_source,
    raise_cycles,
    sidtrace_cadence,
    sidtrace_grid,
)
from .player import MemPlayer
from .reglog import RegWrite, register_writes_from_player
from .roms import poweron_writes


def resolve_ntsc(image: SidImage, clock: Optional[str] = None):
    """Return machine and tune NTSC flags, respecting the clock override."""
    return sidhost.resolve_ntsc(image.header, clock)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def boot(
    machine: Machine,
    image: SidImage,
    subtune=0,
    tune_ntsc=None,
    poweron=None,
    vic=KERNAL_VIC,
):
    """Reset a configured machine into the SID driver, using the current image RAM."""
    return sidhost.boot(
        machine,
        image.header,
        image.mem[image.load : image.end],
        subtune,
        tune_ntsc,
        poweron,
        vic,
    )


_boot = boot
_resolve_ntsc = resolve_ntsc


def to_rows(raw: List[tuple]) -> List[SidtraceRow]:
    """Convert raw SID register changes and interrupt events into timed trace rows."""
    return list(sidhost.timed_rows(raw))


class InterruptHost(sidhost.InterruptHost):
    """A PSID or RSID booted and run as sidplayfp runs it, every interrupt live.

    An RSID's VIC-II has held ``vic`` since power-on, by default the KERNAL's screen-on
    registers; ``vic=()`` leaves it as sidplayfp does, for a row-for-row comparison.

    :meth:`rows` are what sidtrace logs for the same tune; :meth:`grid` and
    :meth:`frames` frame them at the play source's raises as the oracle is framed.
    With ``trap``, once init has returned or the first interrupt is taken, a fetch at
    an address in the machine's ``watch`` set is handed to ``trap(machine)``. The trap
    sets ``watch`` (stale after each banking change) and returns True after running a
    call and moving ``mpu.pc``.
    """

    def __init__(
        self,
        data: Union[bytes, bytearray, SidImage],
        subtune: int = 0,
        *,
        clock: Optional[str] = None,
        cia_new: bool = False,
        poweron=None,
        vic=KERNAL_VIC,
        trap: Optional[Callable[[Machine], bool]] = None,
        backend: Optional[str] = None,
    ):
        image = data if isinstance(data, SidImage) else SidImage.from_bytes(bytes(data))
        header = image.header
        if header is None:
            raise SidParseError("cannot run a bare .prg: image has no SID header")
        if header.is_rsid and header.flags & 0x02:
            raise SidParseError("RSID BASIC tunes need the BASIC interpreter")
        if poweron is None and header.is_rsid:
            poweron = poweron_writes() or KERNAL_VECTORS
        super().__init__(
            header,
            image.mem[image.load : image.end],
            subtune,
            clock=clock,
            cia_new=cia_new,
            poweron=poweron,
            vic=vic,
            trap=trap,
            backend=backend,
        )
        self.framed: Optional[Tuple[str, int]] = None

    def timing(self, chip: int = 0) -> Tuple[Optional[str], Optional[int]]:
        """``(source, cycles_per_frame)`` the oracle frames the rows so far by."""
        rows = self.rows()
        try:
            return play_source(rows, chip) or _most_raised(rows), sidtrace_cadence(
                rows, chip=chip
            )
        except ValueError:
            return None, None

    def grid(self, nframes: int, *, chip: int = 0) -> List[List[int]]:
        """``nframes`` register rows framed as the survey frames the oracle.

        Runs until the play source's raises cover ``nframes`` frames, then frames
        every row at the median raise gap (``oracle.sidtrace_grid``), forward-filled.
        """
        limit = self.start + 4 * nframes * self.frame_cycles + 4 * self.clock_hz
        self.run(self.clock_hz)
        while not self.jammed and self.cycle < limit:
            source, cpf = self.timing(chip)
            raises = raise_cycles(self.rows(), source) if source else []
            covered = _raise_frames(raises, cpf).get(raises[-1], 0) if cpf else 0
            if covered > nframes:
                break
            self.run(max(nframes + 1 - covered, 1) * (cpf or self.frame_cycles))
        rows = self.rows()
        try:
            cpf = sidtrace_cadence(rows, chip=chip)
            grid = sidtrace_grid(rows, chip=chip, cycles_per_frame=cpf)
        except ValueError as exc:
            raise SidParseError("no interrupt was seen to play the tune") from exc
        self.framed = (play_source(rows, chip) or _most_raised(rows), cpf)
        return [grid[min(i, len(grid) - 1)] for i in range(nframes)]

    def frames(
        self,
        *,
        chip: int = 0,
        source: Optional[str] = None,
        cycles_per_frame: Optional[int] = None,
        probe_seconds: float = 2.0,
    ) -> Iterator[List[int]]:
        """Yield register rows one frame at a time, framed at ``source`` raises.

        ``source``/``cycles_per_frame`` default to the oracle's choice over the
        first ``probe_seconds``; a gap of ``k`` frames between raises repeats a
        row ``k`` times. Once the source stops raising, rows advance one frame each.
        """
        if source is None or cycles_per_frame is None:
            self.run(
                max(0, self.start + int(probe_seconds * self.clock_hz) - self.cycle)
            )
            found, cpf = self.timing(chip)
            if found is None:
                raise SidParseError("no interrupt was seen to play the tune")
            source, cycles_per_frame = source or found, cycles_per_frame or cpf
        return self._frames(chip, source, cycles_per_frame)

    def _frames(self, chip: int, source: str, cpf: int) -> Iterator[List[int]]:
        state = [0] * REGS
        pos, prev = 0, None

        def apply(until: int) -> None:
            nonlocal pos
            raw = self.raw
            while pos < len(raw) and raw[pos][0] < until:
                _, ch, register, value = raw[pos]
                if ch == chip and register < REGS:
                    state[register] = (
                        value & 0x0F if register in reg.PW_HI_REGS else value
                    )
                pos += 1

        scan = 0
        while True:
            raise_at = None
            waited = 0
            while raise_at is None:
                raw = self.raw
                while scan < len(raw) and raise_at is None:
                    if raw[scan][1] is None and raw[scan][3] == source:
                        raise_at = raw[scan][0]
                    scan += 1
                if raise_at is None:
                    if self.jammed or waited > 50:
                        apply(self.cycle + 1)
                        yield list(state)
                        self.run(cpf)
                        continue
                    self.run(cpf)
                    waited += 1
            if self.cycle <= raise_at:
                self.run(raise_at + 1 - self.cycle)
            apply(raise_at)
            if prev is not None:
                for _ in range(max(1, (raise_at - prev + cpf // 2) // cpf)):
                    yield list(state)
            prev = raise_at


def _most_raised(rows) -> Optional[str]:
    raised = Counter(r.value for r in rows if r.chip is None and r.value in SOURCES)
    return raised.most_common(1)[0][0] if raised else None


class InterruptPlayer(MemPlayer):
    """A :class:`~pysidtracker.player.MemPlayer` over an :class:`InterruptHost`.

    Each frame is one play-source raise, as the oracle frames its grid; a fresh
    player's :meth:`render_grid` is the host's oracle-framed :meth:`InterruptHost.grid`.
    ``vic`` is the host's, by default sidplayfp's blank chip, so the frames are the oracle's.
    """

    def __init__(
        self,
        data: Union[bytes, bytearray, SidImage],
        subtune: int = 0,
        *,
        clock: Optional[str] = None,
        vic=(),
        trap: Optional[Callable[[Machine], bool]] = None,
        backend: Optional[str] = None,
    ):
        self._data, self._clock, self._trap = data, clock, trap
        self._vic, self._backend = vic, backend
        self.host: Optional[InterruptHost] = None
        self._iter: Optional[Iterator[List[int]]] = None
        self._row = [0] * REGS
        self._played = 0
        super().__init__(b"", 0, subtune)

    def _init(self, subtune: int) -> None:
        self.host = InterruptHost(
            self._data,
            subtune,
            clock=self._clock,
            vic=self._vic,
            trap=self._trap,
            backend=self._backend,
        )

    def _frame(self) -> None:
        if self._iter is None:
            source, cpf = self.host.framed or (None, None)
            self._iter = self.host.frames(source=source, cycles_per_frame=cpf)
            for _ in range(self._played):
                next(self._iter)
        self._row = next(self._iter)
        self._played += 1

    def snapshot(self) -> List[int]:
        return list(self._row)

    def render_grid(self, nframes: int) -> List[List[int]]:
        if self._played:
            return super().render_grid(nframes)
        grid = self.host.grid(nframes)
        self._played = nframes
        self._row = list(grid[-1])
        self.regs = list(self._row)
        return grid


class TunePlayer(EmuPlayer):
    """A PSID/RSID's own ``init``/``play``, one frame per play call, as the oracle plays it.

    A tune with a play address runs as an :class:`~pysidtracker.oracle.EmuPlayer`
    booted from its header (load, init, SID model, PAL/NTSC flag); play address 0
    (the init installs its own interrupt) runs on an :class:`InterruptPlayer`,
    framed at its play source's raises. ``cadence`` is the tune's
    :func:`~pysidtracker.cadence.playroutine_cadence`, ``cycles_per_frame`` its
    period. Errors are raised as ``error_class``, which a format package sets to its
    own :class:`~pysidtracker.errors.SidParseError` subclass.
    """

    error_class: Type[SidParseError] = SidParseError

    def __init__(
        self,
        data: Union[bytes, bytearray, SidImage],
        subtune: int = 0,
        *,
        max_cycles: int = 8_000_000,
    ):
        image = data if isinstance(data, SidImage) else SidImage.from_bytes(bytes(data))
        header = image.header
        if header is None:
            raise self.error_class("cannot play a bare .prg: image has no SID header")
        init = header.init_address or header.real_load_address
        self._sid = image.container + image.image + header.song_length_bytes()
        self._subtune = subtune
        self._cadence: Optional[Cadence] = None
        self._hosted = None if header.play_address else InterruptPlayer(image, subtune)
        super().__init__(
            image.image,
            image.load,
            init,
            header.play_address or init,
            subtune,
            max_cycles=max_cycles,
            sid_model=reg.sid_model_for_flags(header.flags),
            ntsc=header.is_ntsc,
        )

    @property
    def cadence(self) -> Cadence:
        """The tune's play-routine :class:`~pysidtracker.cadence.Cadence` (cached)."""
        if self._cadence is None:
            self._cadence = playroutine_cadence(self._sid, subtune=self._subtune)
        return self._cadence

    @property
    def cycles_per_frame(self) -> int:
        """CPU cycles between play calls (the period a WAV render spaces frames by)."""
        return self.cadence.cycles_per_call

    def _init(self, subtune: int) -> None:
        if self._hosted is None:
            super()._init(subtune)

    def _frame(self) -> None:
        if self._hosted is None:
            super()._frame()
        else:
            self._hosted.play_frame()

    def render_grid(self, nframes: int) -> List[List[int]]:
        """``nframes`` rows; a hosted tune's are framed at its play source's raises.

        A hosted tune whose CPU never entered an interrupt vector (an ``*_entry``
        row) is not playing: it raises ``error_class``.
        """
        if self._hosted is None:
            return super().render_grid(nframes)
        try:
            grid = self._hosted.render_grid(nframes)
        except SidParseError as exc:
            raise self.error_class(str(exc)) from exc
        if not any(
            r[1] is None and r[3].endswith("_entry") for r in self._hosted.host.raw
        ):
            raise self.error_class("no interrupt was seen to play the tune")
        return grid

    def register_writes(self, nframes: int) -> Iterator[RegWrite]:
        """The post-init baseline at clock 0, then ``nframes`` frames a period apart."""
        return register_writes_from_player(self, nframes, self.cycles_per_frame)


def host_cadence(
    image_or_bytes: Union[SidImage, bytes, bytearray],
    *,
    clock: Optional[str] = None,
    subtune: int = 0,
    seconds: float = 10.0,
) -> Cadence:
    """The :class:`~pysidtracker.cadence.Cadence` sidplayfp plays the tune at.

    Runs the host ``seconds`` and measures the play source (most distinct SID
    registers, raised at least 3 times) over its raises after the first.
    """
    host = InterruptHost(image_or_bytes, subtune, clock=clock)
    host.run(int(seconds * host.clock_hz))
    rows = host.rows()
    frame, hz = host.frame_cycles, host.clock_hz
    source = play_source(rows, min_raises=3) if nested(rows) else None
    steady = raise_cycles(rows, source)[1:] if source else []
    if len(steady) < 2:
        return Cadence(frame, None, hz)
    gaps = [b - a for a, b in zip(steady, steady[1:])]
    span = steady[-1] - steady[0]
    trigger = {
        "video_irq": (
            TriggerSource.NTSC_VIDEO
            if frame == mm.NTSC.cycles_per_frame
            else TriggerSource.PAL_VIDEO
        ),
        "cia_irq": TriggerSource.CIA_TIMER,
        "nmi": TriggerSource.NMI_TIMER,
    }[source]
    dynamic = source != "video_irq" and len(set(gaps)) > 1
    per_frame = frame * len(gaps) / span
    return Cadence(round(span / len(gaps)), trigger, hz, None, dynamic, per_frame)


__all__ = [
    "KERNAL_VECTORS",
    "KERNAL_VIC",
    "InterruptHost",
    "InterruptPlayer",
    "TunePlayer",
    "boot",
    "resolve_ntsc",
    "boot_cycle",
    "host_cadence",
    "to_rows",
]
