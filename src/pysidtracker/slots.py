"""A player's ``JMP abs`` slot table at its load address, as disassembler entries.

Each slot (init, play, stop, sound effect...) is an entry of kind ``slot`` in the
``{address: why}`` shape dejennings takes. Imports only numpy and vagrant-moses.
"""

from typing import Dict, Optional

import numpy as np
from vagrant_moses.c64 import psid_iomap

OP_JMP = 0x4C

#: The most slots read at the load address.
MOST_SLOTS = 16

SLOT = "slot"

#: The ``$01`` an RSID's code runs under (BASIC, KERNAL and I/O in).
RSID_PORT = 0x37


def slot_entries(mem, load: int, loaded=None, most: int = MOST_SLOTS) -> Dict[int, str]:
    """``{address: "slot"}`` of the ``JMP abs`` run at ``load`` of the C64 memory ``mem``.

    The run ends at a byte not ``JMP``, a slot not wholly in ``loaded`` (bool [65536],
    default all) or in memory, a slot whose target is not loaded, or after ``most``.
    """
    mem = np.asarray(mem, dtype=np.uint8)
    if loaded is None:
        loaded = np.ones(len(mem), dtype=bool)
    loaded = np.asarray(loaded, dtype=bool)
    out: Dict[int, str] = {}
    at = int(load)
    for _ in range(most):
        if at + 3 > len(mem) or mem[at] != OP_JMP or not loaded[at : at + 3].all():
            break
        if not loaded[int(mem[at + 1]) | int(mem[at + 2]) << 8]:
            break
        out[at] = SLOT
        at += 3
    return out


def add_slots(img, most: Optional[int] = None, port: Optional[int] = None):
    """Add :func:`slot_entries` at ``img.header["load"]`` to the dejennings ``Image``.

    A new slot's ``$01`` is ``port``, else ``$37`` for an RSID (``img.kind``), else the
    PSID driver's; an entry ``img`` already holds keeps its kind and port. Returns ``img``.
    """
    found = slot_entries(
        img.mem,
        img.header["load"],
        img.loaded(),
        MOST_SLOTS if most is None else most,
    )
    rsid = getattr(img, "kind", None) == "rsid"
    for addr, why in found.items():
        bank = port if port is not None else RSID_PORT if rsid else psid_iomap(addr)
        img.entry(addr, why, img.ports.get(addr, bank))
    return img
