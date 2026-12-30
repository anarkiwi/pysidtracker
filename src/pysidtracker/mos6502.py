"""Static walkers the ``py*`` format readers find player entry points with, and a SID
write-capturing flat memory. Opcodes, their classes and lengths are deity_informant_6502's
(:mod:`deity_informant_6502.isa`, ``deity_informant_analysis.flow.graph``).
"""

from __future__ import annotations

from typing import Collection, List, Optional, Set, Tuple

from deity_informant_analysis.flow.graph import LEN, STOPS
from deity_informant_analysis.flow.semantics import opcode
from vagrant_moses.memmap import SID_BASE
from vagrant_moses.sidorder import REGS

MEM_SIZE = 0x10000

OP_JSR = opcode("JSR", "abs")
OP_JMP = opcode("JMP", "abs")
OP_LDX_IMM = opcode("LDX", "imm")
OP_INX = opcode("INX", "impl")

#: Opcodes after which control does not fall through and that :func:`walk_calls` does not
#: follow: BRK, RTI, RTS, JMP (ind) and the JAMs.
RETURN_OPS = STOPS - {OP_JMP}


class SidWriteCapturingMemory:
    """A flat 6502 address space that records writes into the SID register band.

    Seeded with ``image`` at ``load``. Reads and writes wrap to 16 bits; a write
    whose address falls in ``$D400..$D400+REGS`` is captured as a
    ``(reg, val)`` pair (``reg = addr - SID_BASE``) for the frame's reglog.
    """

    __slots__ = ("mem", "_writes")

    def __init__(self, image: bytes, load: int):
        self.mem = bytearray(MEM_SIZE)
        load &= 0xFFFF
        self.mem[load : load + len(image)] = image
        self._writes: List[Tuple[int, int]] = []

    def r(self, addr: int) -> int:
        """Read a byte (16-bit address wrap)."""
        return self.mem[addr & 0xFFFF]

    def w(self, addr: int, val: int) -> None:
        """Write a byte; SID-band writes are also captured for the reglog."""
        addr &= 0xFFFF
        val &= 0xFF
        self.mem[addr] = val
        reg = addr - SID_BASE
        if 0 <= reg < REGS:
            self._writes.append((reg, val))

    def take(self) -> List[Tuple[int, int]]:
        """Return and clear this frame's captured SID ``(reg, val)`` writes."""
        out = self._writes
        self._writes = []
        return out


def peek_word(image, addr: int) -> int:
    """The little-endian word at ``addr`` of ``image`` (anything with ``peek``)."""
    return image.peek(addr) | (image.peek(addr + 1) << 8)


def follow_jmp(image, addr: int) -> int:
    """``addr``, or where the chain of ``JMP abs`` trampolines at it leads.

    ``image`` is anything with ``peek(addr)`` (a :class:`~pysidtracker.SidImage`).
    """
    seen: Set[int] = set()
    while image.peek(addr) == OP_JMP and addr not in seen:
        seen.add(addr)
        addr = peek_word(image, addr + 1)
    return addr


def walk_calls(
    image, addr: int, targets: Collection[int], seen: Optional[Set[int]] = None
) -> Optional[int]:
    """The first of ``targets`` that the code at ``addr`` reaches, depth first.

    Follows ``JMP abs`` and descends into ``JSR abs`` targets, falling through
    otherwise, until a stop (:data:`RETURN_OPS`) or a revisit.
    """
    seen = set() if seen is None else seen
    while addr not in seen:
        if addr in targets:
            return addr
        seen.add(addr)
        op = image.peek(addr)
        target = peek_word(image, addr + 1)
        if op == OP_JMP:
            addr = target
            continue
        if op == OP_JSR:
            found = walk_calls(image, target, targets, seen)
            if found is not None:
                return found
        if op in RETURN_OPS:
            return None
        addr = (addr + int(LEN[op])) & 0xFFFF
    return None


def track_x(image, target: int, x: int, goal: int, budget: int = 8) -> Tuple[int, bool]:
    """``(x, reaches_goal)``: follow ``target``'s ``INX``/``LDX #n``/``JMP`` chain.

    ``x`` is updated as each instruction would; stops with ``True`` on reaching
    ``goal`` and ``False`` on any other instruction or after ``budget`` steps.
    """
    for _ in range(budget):
        if target == goal:
            return x, True
        op = image.peek(target)
        if op == OP_INX:
            x = (x + 1) & 0xFF
            target = (target + 1) & 0xFFFF
        elif op == OP_LDX_IMM:
            x = image.peek(target + 1)
            target = (target + 2) & 0xFFFF
        elif op == OP_JMP:
            target = peek_word(image, target + 1)
        else:
            return x, False
    return x, False


def called_x_values(image, start: int, goal: int, budget: int = 16) -> Tuple[int, ...]:
    """The X values at which the code from ``start`` calls ``goal``.

    Walks straight-line code with ``X = 0``; ``LDX #n`` / ``INX`` set X, each
    ``JSR``/``JMP`` resolvable to ``goal`` (through :func:`track_x`) records the
    X it arrives with, a ``JSR`` continues with that X and a ``JMP`` or any
    unrecognised instruction ends the walk.
    """
    out: List[int] = []
    x = 0
    pc = start
    for _ in range(budget):
        op = image.peek(pc)
        if op == OP_LDX_IMM:
            x = image.peek(pc + 1)
            pc = (pc + 2) & 0xFFFF
        elif op == OP_INX:
            x = (x + 1) & 0xFF
            pc += 1
        elif op in (OP_JSR, OP_JMP):
            x, hit = track_x(image, peek_word(image, pc + 1), x, goal)
            if not hit:
                break
            out.append(x)
            if op == OP_JMP:
                break
            pc = (pc + 3) & 0xFFFF
        else:
            break
    return tuple(out)
