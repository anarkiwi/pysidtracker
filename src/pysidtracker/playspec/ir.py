"""The bound, instance-specialised playspec IR both backends execute.

Expressions: :class:`K`, :class:`Rd`, :class:`V`, :class:`Op` (``vol``: a read of a
``volatile`` cell, an input of the call that is never folded or shared). Statements: ``("wr", a, v)``,
``("set", n, v)``, ``("if", c, then, else)``, ``("loop", c, body, bound, line)``,
``("assert", c, what)``, ``("hook", stream_index, base)`` and
``("native", addr, ((reg, v), ...), resume)`` (run 6502 code from ``addr`` until it
reaches ``resume``; opaque to the solver), ``("call", id)`` (run ``Program.procs[id]``;
its variables are global, so arguments and results pass by name) and ``("finish",)``
(the whole call ends).

Event-driven objects stay typed through every stage. ``("fire", event, body)`` runs ``body``,
the reactions of the objects to ``event`` (a transparent block). ``("obj", name, event, out,
operands, reads, writes, dynamic, owns)`` is one reaction of ``Program.objects[name]``: it
evaluates ``operands``, steps the object on memory, and assigns the boolean ``out`` (None: no
variable) whether the step wrapped; ``reads`` (address intervals) and ``writes`` (addresses)
bound its memory accesses, ``dynamic`` lists ``(operand, extra)``: it also reads the bytes
from that operand's address up to ``extra`` above it, and ``owns`` names the ``state``
variables it reads and may assign (an object's byte :class:`Own` of one). So a pass that has not seen the object's
kind can still treat it as one opaque, deterministic step.

``Op("lut", w, (K(table, w), index))`` is item ``index`` of the constant ``table`` (a ``K`` whose
``v`` is the tuple of items: a ``ro`` array state); ``Op("aget", w, (index, e0, ..., en))`` is
``e_index``, the elements being the array state's variables (so a pass sees what it reads). An
index past the items is a ``SpecRuntimeError``; ``Program.arrays`` maps an array's key to its element
variables, which are controls keyed ``key[i]``.

``Op("note", w, (K(clock), K(part), K(offset), index))`` (standard note mode only) is
the :func:`~pysidtracker.notes.table` entry at ``index``, which the solver rejects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple


class K(NamedTuple):
    """A constant of width ``w`` (0: untyped static integer; ``v`` None: unknown; a tuple of
    ints: the table of a ``lut``)."""

    v: Optional[int]
    w: int


class Own(NamedTuple):
    """Byte ``lane`` of the ``state`` variable ``n``: where an object keeps a value the spec
    owns at no address."""

    n: str
    lane: int


class Rd(NamedTuple):
    """The byte at 16-bit address ``a``."""

    a: tuple


class V(NamedTuple):
    """A variable ``n`` of width ``w``."""

    n: str
    w: int


class Op(NamedTuple):
    """Operator ``op`` of result width ``w`` over ``a``."""

    op: str
    w: int
    a: tuple


def width(expr) -> int:
    """The bit width of ``expr`` (1 for a truth value)."""
    return 8 if isinstance(expr, Rd) else expr.w


def subexprs(e) -> tuple:
    """The direct operands of expression ``e``."""
    if isinstance(e, Rd):
        return (e.a,)
    return e.a if isinstance(e, Op) else ()


def walk(e):
    """Every node of expression ``e``."""
    stack = [e]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(subexprs(node))


def stmt_exprs(s) -> tuple:
    """The expressions statement ``s`` evaluates itself (not its arms')."""
    tag = s[0]
    if tag == "wr":
        return (s[1], s[2])
    if tag in ("set", "hook"):
        return (s[2],)
    if tag in ("if", "loop", "assert"):
        return (s[1],)
    if tag == "native":
        return (s[1], s[3], *(v for _r, v in s[2]))
    if tag == "obj":
        return s[4]
    return ()


def branches(s) -> tuple:
    """The statement lists nested in statement ``s``."""
    if s[0] == "if":
        return (s[2], s[3])
    return (s[2],) if s[0] in ("loop", "fire") else ()


def with_arms(s, arms) -> tuple:
    """Statement ``s`` with its :func:`branches` replaced by ``arms``."""
    if s[0] == "fire":
        return ("fire", s[1], arms[0])
    return ("if", s[1], *arms) if s[0] == "if" else ("loop", s[1], arms[0], *s[3:])


def statements(stmts):
    """Every statement in ``stmts``, nested ones included."""
    for s in stmts:
        yield s
        for arm in branches(s):
            yield from statements(arm)


def var_widths(*bodies, first: bool = False) -> Dict[str, int]:
    """The width of each variable the statements ``bodies`` assign or read: an
    assigned value's, an object's wrap flag (1), or that of a read in an expression,
    the last read's unless ``first`` (then the first mention's)."""
    out: Dict[str, int] = {}

    def note(name, w, read):
        if read and not first:
            out[name] = w
        else:
            out.setdefault(name, w)

    for body in bodies:
        for s in statements(body):
            if s[0] == "set":
                note(s[1], width(s[2]), False)
            if s[0] == "obj" and s[3]:
                note(s[3], 1, False)
            for e in stmt_exprs(s):
                for n in walk(e):
                    if isinstance(n, V):
                        note(n.n, n.w, True)
    return out


def _signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value >> (bits - 1) else value


_FOLD = {
    "add": lambda m, a, b: (a + b) & m,
    "sub": lambda m, a, b: (a - b) & m,
    "mul": lambda m, a, b: (a * b) & m,
    "and": lambda m, a, b: a & b,
    "or": lambda m, a, b: a | b,
    "xor": lambda m, a, b: a ^ b,
    "shl": lambda m, a, b: (a << b) & m,
    "shr": lambda m, a, b: a >> b,
    "not": lambda m, a: a ^ m,
    "neg": lambda m, a: -a & m,
    "zext": lambda m, a: a,
    "sext": lambda m, a: a | 0xFF00 if a & 0x80 else a,
    "lo": lambda m, a: a & 0xFF,
    "hi": lambda m, a: a >> 8,
    "word": lambda m, a, b: a | b << 8,
    "ite": lambda m, c, a, b: a if c else b,
    "eq": lambda m, a, b: int(a == b),
    "ne": lambda m, a, b: int(a != b),
    "ult": lambda m, a, b: int(a < b),
    "ule": lambda m, a, b: int(a <= b),
    "land": lambda m, a, b: a & b,
    "lor": lambda m, a, b: a | b,
    "lnot": lambda m, a: a ^ 1,
    "own": lambda m, a, b: int(a == b),
    "lut": lambda m, table, i: table[i],
    "aget": lambda m, i, *items: items[i],
}


def evaluate(op: str, w: int, args, arg_width: int = 8) -> int:
    """``op`` of width ``w`` over integer ``args`` (``arg_width``: signed compare operands)."""
    if op in ("slt", "sle"):
        a, b = (_signed(v, arg_width) for v in args)
        return int(a < b if op == "slt" else a <= b)
    return _FOLD[op]((1 << max(w, 1)) - 1, *args)


@dataclass
class Cell:
    """A cell bound to ``place`` ``(addr,)`` or ``(lo, hi)``; ``length`` None for a scalar.

    ``notes`` is ``(part, offset)`` when the cell holds a note table: ``part`` its
    :data:`~pysidtracker.notes.PARTS` key and ``offset`` the note of index 0; ``bits`` maps
    a named bit field to its ``(low, high)`` bit positions; ``pack`` is ``(k, w)`` for a
    ``w``-bit register stored as ``k`` bits of its first byte and the rest in the second.
    """

    name: str
    owner: str
    typ: str
    length: Optional[int]
    place: Tuple[Optional[int], ...]
    attrs: frozenset
    line: int
    notes: Optional[Tuple[str, int]] = None
    record: Optional[str] = None
    bits: Optional[Dict[str, Tuple[int, int]]] = None
    pack: Optional[Tuple[int, int]] = None

    def extent(self) -> List[int]:
        """Every byte address the declaration spans (empty while unbound)."""
        if None in self.place or (self.length is not None and self.length < 0):
            return []
        count = self.length or 1
        if len(self.place) == 2:
            return [(p + i) & 0xFFFF for p in self.place for i in range(count)]
        size = 1 if self.typ == "u8" else 2
        return [(self.place[0] + i) & 0xFFFF for i in range(count * size)]


@dataclass
class Obj:
    """An event-driven object bound to byte addresses (see :mod:`.objects`).

    ``kind`` is ``counter``, ``owner``, ``accum`` or ``cursor``; ``locs`` maps each role to
    its byte addresses ``(lo,)`` or ``(lo, hi)``; ``spec`` is the kind's static structure;
    ``reactions`` maps an event to the action it triggers; ``fires`` is the event a wrap
    fires; ``grammar`` indexes :attr:`Program.grammars` for a cursor's stream.
    """

    name: str
    kind: str
    owner: str
    locs: Dict[str, Tuple[Optional[int], ...]]
    spec: tuple
    reactions: Dict[str, tuple]
    fires: Optional[str] = None
    grammar: Optional[int] = None
    line: int = 0
    tabs: tuple = ()

    def arity(self) -> int:
        """The operands a reaction takes."""
        if self.kind == "cursor":
            return self.spec[2] + 1
        return {"counter": 2, "owner": 3, "accum": 2}[self.kind]

    def widths(self) -> Tuple[int, ...]:
        """The width of each operand."""
        loc = 8 * len(self.locs.get("cell", self.locs.get("pos", (0,))))
        if self.kind == "counter":
            gated = any(len(a) > 2 for a in self.reactions.values())
            return (1 if gated else loc, loc)
        if self.kind == "owner":
            return (loc, loc, 1)
        if self.kind == "accum":
            return (loc, loc)
        return (16,) * self.spec[2] + (loc,)


@dataclass
class Program:
    """A lowered frame (or one routine): its statements, variables and declarations.

    ``standard`` is the clock in Hz when reads of declared note tables are lowered to
    the standard note words (None: they read memory). ``outorder`` and ``sid`` are the write
    order and the SID base an ``output`` declaration states.
    """

    name: str
    body: list
    signals: List[Tuple[str, int, int]] = field(default_factory=list)
    controls: List[Tuple[str, int, int]] = field(default_factory=list)
    keys: Dict[str, str] = field(default_factory=dict)
    arrays: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    cells: List[Cell] = field(default_factory=list)
    invariants: List[Tuple[str, object]] = field(default_factory=list)
    assumes: List[object] = field(default_factory=list)
    grammars: List[Tuple[str, int]] = field(default_factory=list)
    grammar_arrays: Dict[int, Tuple[str, tuple]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    order: List[str] = field(default_factory=list)
    inputs: Dict[str, int] = field(default_factory=dict)
    natives: list = field(default_factory=list)
    procs: Dict[str, list] = field(default_factory=dict)
    standard: Optional[int] = None
    objects: Dict[str, Obj] = field(default_factory=dict)
    events: Dict[str, Optional[str]] = field(default_factory=dict)
    outorder: Optional[str] = None
    sid: Optional[int] = None


__all__ = ["Cell", "K", "Obj", "Op", "Program", "Rd", "V", "evaluate", "width"]
