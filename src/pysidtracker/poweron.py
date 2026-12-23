"""libsidplayfp's power-on C64 RAM: the machine a PSID or RSID boots onto.

The fill is vagrant-moses' ``c64.poweron_ram`` (``ram_pattern`` wraps it
mutable); ``power_on_ram`` layers the PSID driver's ``$0000-$03FE`` clear and
zeroed SID port on it, and ``place_tune`` loads a tune with the BASIC ``LOAD``
pointers. RSID tunes boot from the fetched ``roms.poweron_writes``.
"""

from __future__ import annotations

from vagrant_moses import c64
from vagrant_moses import memmap as mm

from vagrant_moses.sidhost import (
    BASIC_END_POINTERS,
    BASIC_START_POINTER,
    PSID_DRIVER_CLEARED,
    place_tune,
)


def ram_pattern() -> bytearray:
    """libsidplayfp's power-up RAM (vagrant-moses ``c64.poweron_ram``), mutable."""
    return bytearray(c64.poweron_ram())


def power_on_ram() -> bytearray:
    """The PSID start-up image a player or the flat emulator boots from.

    The power-on RAM (:func:`ram_pattern`) with the PSID driver's ``$0000-$03FE``
    clear and the uninitialised SID register file at 0, as libsidplayfp plays it.
    """
    ram = ram_pattern()
    ram[:PSID_DRIVER_CLEARED] = bytes(PSID_DRIVER_CLEARED)
    ram[mm.SID_BASE : mm.SID_LAST + 1] = bytes(mm.SID_LAST + 1 - mm.SID_BASE)
    return ram


def psid_init_bank(init_address: int) -> int:
    """The driver's ``$01`` bank register before ``init`` (vagrant-moses ``c64.psid_iomap``)."""
    return c64.psid_iomap(init_address)


def psid_play_bank(play_address: int) -> int:
    """The driver's ``$01`` bank register around the play calls (play's ROM in).

    ``psiddrv`` sets this around every play call, so a play in ``$A000-$CFFF``
    reads the RAM behind the BASIC window (the tune's loaded data), not ROM.
    """
    return c64.psid_iomap(play_address)


__all__ = [
    "BASIC_END_POINTERS",
    "BASIC_START_POINTER",
    "PSID_DRIVER_CLEARED",
    "place_tune",
    "power_on_ram",
    "psid_init_bank",
    "psid_play_bank",
    "ram_pattern",
]
