"""dejennings over SID files: a PSID/RSID as a dejennings ``Image`` with its entries, and
``pysidtracker dis``, every dejennings command with ``.sid`` input. Anything else (a PRG, a
VICE snapshot, a dump, ``PATH@ADDR``) is dejennings' own loader.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import dejennings
from dejennings.cli import main as dejennings_main
from vagrant_moses.c64 import psid_iomap

from .errors import SidError
from .image import SidImage
from .mos6502 import OP_JMP

#: The most ``JMP abs`` slots at the load address taken as entries.
SLOTS = 16
#: Where a BASIC program loads; an RSID there without init starts at its ``SYS`` line.
BASIC_LOAD = 0x0801


def _slots(img: "dejennings.Image", at: int) -> None:
    """Entries of the ``JMP abs`` slots at ``at`` (a player's table beside init and play)
    whose targets are loaded."""
    loaded = img.loaded()
    for _ in range(SLOTS):
        if img.mem[at] != OP_JMP or not loaded[at : at + 3].all():
            return
        target = int(img.mem[at + 1]) | int(img.mem[at + 2]) << 8
        if not loaded[target]:
            return
        img.entry(at, "slot", img.ports.get(at, psid_iomap(at)))
        at += 3


def sid_image(data: bytes) -> "dejennings.Image":
    """The dejennings ``Image`` of the PSID/RSID ``data``: its data at the load address, the
    header's fields, and entries init (the load address when 0), play when not 0 and the
    ``JMP`` slots, each with the ``$01`` the driver banks in (``$37`` for an RSID).

    Raises:
      dejennings.LoadError: ``data`` is not a SID file pysidtracker reads.
    """
    try:
        tune = SidImage.from_sid(bytes(data))
    except SidError as exc:
        raise dejennings.LoadError(str(exc)) from exc
    head = tune.header
    rsid, load, init = head.is_rsid, tune.load, head.init_address
    if rsid and load == BASIC_LOAD and init == 0:
        img = dejennings.load_bytes(load.to_bytes(2, "little") + tune.image, kind="prg")
    else:
        img = dejennings.Image().place(load, tune.image)
    img.kind = "rsid" if rsid else "psid"
    img.header = {
        "load": load,
        "init": init,
        "play": head.play_address,
        "songs": head.songs,
        "start": head.start_song,
        "name": head.name,
        "author": head.author,
        "released": head.released,
    }
    init = init or load
    img.entry(init, "init", 0x37 if rsid else psid_iomap(init))
    if head.play_address:
        play = head.play_address
        img.entry(play, "play", 0x37 if rsid else psid_iomap(play))
    _slots(img, load)
    return img


def load(path, base: Optional[int] = None, kind: Optional[str] = None):
    """A dejennings ``cli.main`` loader: :func:`sid_image` of a PSID/RSID file, else
    ``dejennings.load``."""
    if base is None and kind is None:
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
        except OSError:
            magic = b""
        if magic in (b"PSID", b"RSID"):
            return sid_image(Path(path).read_bytes())
    return dejennings.load(path, base, kind)


def main(argv: Optional[List[str]] = None) -> int:
    """``pysidtracker dis COMMAND IMAGE ...``: dejennings' ``COMMAND`` (``dis``, ``xref``,
    ``find``, ``info``, ``hex``, ``trace``) with a ``.sid`` read by :func:`sid_image`.
    """
    return dejennings_main(argv, loader=load, prog="pysidtracker dis")


__all__ = ["BASIC_LOAD", "SLOTS", "load", "main", "sid_image"]
