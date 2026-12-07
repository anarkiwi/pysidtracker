"""Shared argparse scaffold for the ``py*`` command-line tools.

Each leaf CLI dispatches ``args.func(args)`` and wraps its own parse error plus
``OSError`` into an ``error: ...``/exit-1 message; :func:`run_cli` owns that
loop, and :func:`add_reglog_command`/:func:`add_wav_command`/
:func:`add_grammar_command`/:func:`print_info` establish the shared ``song``/
``--seconds``/``--model``/``--subtune`` arguments and metadata printout every
tool repeats; :func:`address` is the C64 address argument type.
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable, Optional, Sequence

from .audio import CHIP_MODELS

Handler = Callable[[argparse.Namespace], object]
ParserFactory = Callable[[], argparse.ArgumentParser]


def run_cli(
    build_parser: ParserFactory,
    error_class: type,
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Parse ``argv``, dispatch ``args.func(args)``, return a process exit code.

    ``build_parser`` returns the configured :class:`argparse.ArgumentParser`.
    An ``error_class`` (the tool's parse error) or ``OSError`` raised by the
    handler is printed as ``error: ...`` and mapped to exit code 1.
    """
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (error_class, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _add_output_command(subparsers, name, help_text, output_help, handler, song_help):
    """Add subcommand ``name`` taking ``song output --seconds``, run by ``handler``."""
    parser = subparsers.add_parser(name, help=help_text)
    parser.add_argument("song", help=song_help)
    parser.add_argument("output", help=output_help)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.set_defaults(func=handler)
    return parser


def add_reglog_command(subparsers, handler: Handler, *, song_help: str = "input tune"):
    """Add the shared ``reglog`` subcommand (``song output --seconds``)."""
    return _add_output_command(
        subparsers,
        "reglog",
        "write a SID register log",
        "register log file to write",
        handler,
        song_help,
    )


def add_wav_command(subparsers, handler: Handler, *, song_help: str = "input tune"):
    """Add the shared ``wav`` subcommand (``song output --seconds --model``)."""
    parser = _add_output_command(
        subparsers,
        "wav",
        "render through an emulated SID",
        "WAV file to write",
        handler,
        song_help,
    )
    parser.add_argument("--model", choices=CHIP_MODELS, default="8580")
    return parser


def add_grammar_command(subparsers, handler: Handler, *, song_help: str = "input tune"):
    """Add the shared ``grammar`` subcommand (``song --subtune``), which prints
    each song stream's parse tree (:meth:`ByteGrammar.listing`)."""
    parser = subparsers.add_parser(
        "grammar", help="print the parse tree of every song stream"
    )
    parser.add_argument("song", help=song_help)
    parser.add_argument("--subtune", type=int, default=0, help="0-based subtune")
    parser.set_defaults(func=handler)
    return parser


def address(text: str) -> int:
    """A C64 address argument: ``$C000``, ``0xC000`` or decimal, ``0``-``$FFFF``."""
    try:
        value = int(text.replace("$", "0x", 1) if text[:1] == "$" else text, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a C64 address: {text!r}") from exc
    if not 0 <= value <= 0xFFFF:
        raise argparse.ArgumentTypeError(f"C64 address out of range: {text!r}")
    return value


def hex_addr(value: str) -> int:
    """A hex C64 address: ``1000``, ``0x1000``, or ``$1000``."""
    text = value[1:] if value[:1] == "$" else value
    try:
        return int(text, 16)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a hex C64 address, got {value!r}"
        ) from exc


def print_info(
    name: str,
    author: str,
    released: str,
    load: int,
    init: int,
    play: int,
    *,
    file=None,
) -> None:
    """Print the shared tune-metadata block."""
    out = file if file is not None else sys.stdout
    print(f"name:     {name}", file=out)
    print(f"author:   {author}", file=out)
    print(f"released: {released}", file=out)
    print(f"load:     ${load:04X}", file=out)
    print(f"init:     ${init:04X}", file=out)
    print(f"play:     ${play:04X}", file=out)
