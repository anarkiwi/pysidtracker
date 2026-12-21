"""Shared base for the pure-Python C64 SID tracker parsers.

Provides the one PSID/RSID container parser, the loaded-image model, the source
dispatch, the error hierarchy, and the packed/relocating playroutine detector
that the ``py*`` format packages (pygoattracker, pysidwizard, pydmcsid,
pyfuturecomposer, pymusicassembler, pydefmon, pyjch) build on for a consistent
API.
"""

import ast
import importlib
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import mos6502, notefreq, registers
    from .d64 import D64File, read_d64
    from .audio import (
        default_device,
        frames_to_seconds,
        render_player_samples,
        render_player_wav,
        render_samples,
        render_wav,
        resolve_device,
        seconds_to_frames,
    )
    from .base import BaseSidParser
    from .cadence import (
        Cadence,
        TriggerSource,
        cadence_from_latch,
        cadence_info,
        playroutine_cadence,
    )
    from .bytegrammar import (
        REACH,
        BitField,
        BitmapPostLex,
        ByteGrammar,
        Parsed,
        fits,
        select_rule,
    )
    from .cli import (
        add_grammar_command,
        add_reglog_command,
        add_wav_command,
        address,
        print_info,
        run_cli,
    )
    from .codescan import (
        ChainError,
        CodePattern,
        Match,
        RoutineChain,
        SiteMatch,
        SitePattern,
        find_code_all,
        find_code_first,
        code_match_at,
    )
    from .disasm import disassemble, entry_labels, image_after_init
    from .editorio import editor_io
    from .detect import (
        CellRead,
        CellWrite,
        Detection,
        InitEffects,
        Jumps,
        PlayroutineKind,
        Recognizer,
        detect_playroutine,
        init_diff,
        init_effects,
        is_jmp_vector,
        resolve_entry_points,
        run_init,
        subtune_selection,
    )
    from .decrunch import native_decrunch
    from .emu import observe_data_access, run_to_rts, set_iomap, wire_mpu
    from .errors import (
        AudioUnavailable,
        EmulatorUnavailable,
        IncompleteComparison,
        KernalHostError,
        PackageErrors,
        SidError,
        SidFormatError,
        SidParseError,
        make_package_errors,
        reraise_as,
    )
    from .facets import (
        Facet,
        FacetRegistry,
        Finding,
        Variant,
        on_off_detector,
        pattern_detector,
        probe_detector,
        reference_detector,
    )
    from .locate import (
        Located,
        Rejection,
        Strategy,
        locate,
        variant_facet,
    )
    from .automaton import layout_chains, minimise, number_chains
    from .editor import editor_replay, ram_image, run_editor
    from .formats import (
        CANONICAL,
        FormatCommand,
        SidFormat,
        discover_formats,
        find_format,
        recognize_format,
        start_subtune,
    )
    from .fixtures import (
        CsdbFetchError,
        NativeFixture,
        SumEntry,
        add_fixtures_commands,
        default_native_cache,
        fetch_csdb,
        fixture,
        index_media,
        load_manifest,
        make_native_fixtures,
        manifest_from_cache,
        read_sums,
        sums_path,
        write_manifest,
    )
    from .image import MEM_SIZE, SidImage, load_prefix, parse_prg, require_ram
    from .io import ByteCursor, byte_range, check
    from .kernalhost import KernalHost, sys_addr
    from .loader import (
        is_ntsc,
        is_rsid,
        load_psid,
        psid_image,
        psid_speed,
        psid_songs,
        speed_cia,
    )
    from .mos6502 import (
        SidWriteCapturingMemory,
        called_x_values,
        follow_jmp,
        track_x,
        walk_calls,
    )
    from .notefreq import (
        NTSC_FREQ_HI,
        NTSC_FREQ_LO,
        PAL_FREQ_HI,
        PAL_FREQ_LO,
        NoteFreqTable,
        locate_note_freq,
    )
    from .oracle import (
        SIDTRACE_IMAGE,
        EmuPlayer,
        Entry,
        ShortTrace,
        SidtraceRow,
        SidtraceUnavailable,
        aligned_match,
        cached_sidtrace,
        grid_from_calls,
        grid_from_writes,
        handler_sources,
        play_seconds,
        play_source,
        raise_cycles,
        run_until,
        read_sidtrace,
        read_sidwr,
        register_grid,
        render_seconds,
        run_sidtrace,
        sidtrace_cadence,
        sidtrace_calls,
        sidtrace_grid,
    )
    from .player import MemPlayer
    from .poweron import (
        PSID_DRIVER_CLEARED,
        place_tune,
        power_on_ram,
        psid_init_bank,
        psid_play_bank,
        ram_pattern,
    )
    from .provenance import (
        Insn,
        Provenance,
        Step,
        Write,
        decode_insn,
        explain,
        format_explain,
        format_watch,
        trace_frames,
        watch_grid,
    )
    from .irqhost import InterruptHost, InterruptPlayer, TunePlayer, host_cadence
    from .registers import (
        PW_HI_REGS,
        SID_VOICE_OFFSET,
        SID_VOICES,
        RegisterStore,
        attack_decay,
        cycles_per_frame_for_flags,
        find_register_stores,
        sustain_release,
    )
    from .reglog import (
        DEFAULT_WRITE_SPACING,
        REGLOG_HEADER,
        RegWrite,
        frame_writes,
        read_reglog,
        register_writes_from_player,
        write_reglog,
    )
    from .slots import add_slots, slot_entries
    from .roms import (
        BASIC_BOOT,
        BASIC_RUN,
        DEFAULT_ROMS,
        DEFAULT_ROM_MIRROR,
        KERNAL_BOOT,
        ROMS,
        Rom,
        RomFetchError,
        apply_roms,
        default_rom_cache,
        fetch_rom,
        resolve_rom,
        rom_image,
        roms_available,
    )
    from .relocate import relocate_operands, walk_code
    from .songlength import (
        calls_per_second,
        read_songlengths,
        song_calls,
        song_calls_all,
    )
    from .source import Source, read_bytes
    from .variants import (
        Block,
        NormInsn,
        ROW_FIELDS,
        Signature,
        build_signature,
        cluster,
        diff_signatures,
        format_diff,
        nearest_ref,
        variants,
    )
    from .testing import (
        DEFAULT_MIRROR,
        ChecksumMismatch,
        TuneFetchError,
        assert_matches,
        assert_oracle_match,
        default_cache,
        default_tune_cache,
        fetch_archive_member,
        fetch_disk,
        fetch_prgs,
        fetch_tune,
        fetch_verified,
        gather_tune_relpaths,
        make_oracle_fixtures,
        make_tune_fixtures,
        oracle_grid,
        resolve_tune,
        song_frames,
        song_length,
        whole_song,
    )
    from .trace import InitTrace, init_arguments, trace_init, trace_init_argument
    from .whydiff import (
        Divergence,
        PyTrace,
        Side,
        cpu_history,
        cpu_side,
        explain_cell,
        explain_divergence,
        explain_state,
        python_side,
    )

__version__ = "0.78.0"

__all__ = [
    "add_slots",
    "slot_entries",
    "REACH",
    "BitField",
    "BitmapPostLex",
    "ByteGrammar",
    "Parsed",
    "fits",
    "select_rule",
    "add_grammar_command",
    "address",
    "reraise_as",
    "load_prefix",
    "require_ram",
    "relocate_operands",
    "walk_code",
    "AudioUnavailable",
    "BASIC_BOOT",
    "BASIC_RUN",
    "BaseSidParser",
    "ByteCursor",
    "Cadence",
    "CellRead",
    "CellWrite",
    "CodePattern",
    "CsdbFetchError",
    "InitEffects",
    "Jumps",
    "NativeFixture",
    "SiteMatch",
    "SitePattern",
    "SumEntry",
    "add_fixtures_commands",
    "default_native_cache",
    "fetch_csdb",
    "fixture",
    "index_media",
    "load_manifest",
    "load_psid",
    "make_native_fixtures",
    "manifest_from_cache",
    "read_sums",
    "write_manifest",
    "D64File",
    "DEFAULT_MIRROR",
    "DEFAULT_ROMS",
    "DEFAULT_ROM_MIRROR",
    "DEFAULT_WRITE_SPACING",
    "Detection",
    "EmuPlayer",
    "Entry",
    "EmulatorUnavailable",
    "FormatCommand",
    "InitTrace",
    "KERNAL_BOOT",
    "KernalHost",
    "KernalHostError",
    "MEM_SIZE",
    "Match",
    "MemPlayer",
    "NTSC_FREQ_HI",
    "NTSC_FREQ_LO",
    "NoteFreqTable",
    "PAL_FREQ_HI",
    "PAL_FREQ_LO",
    "PSID_DRIVER_CLEARED",
    "PW_HI_REGS",
    "PackageErrors",
    "PlayroutineKind",
    "REGLOG_HEADER",
    "ROMS",
    "Recognizer",
    "RegWrite",
    "RegisterStore",
    "Rom",
    "RomFetchError",
    "SIDTRACE_IMAGE",
    "SID_VOICES",
    "SID_VOICE_OFFSET",
    "SidError",
    "SidFormat",
    "SidFormatError",
    "SidImage",
    "SidParseError",
    "SidWriteCapturingMemory",
    "SidtraceRow",
    "ShortTrace",
    "SidtraceUnavailable",
    "Source",
    "TriggerSource",
    "ChecksumMismatch",
    "TuneFetchError",
    "Insn",
    "Provenance",
    "Step",
    "Write",
    "__version__",
    "decode_insn",
    "explain",
    "format_explain",
    "format_watch",
    "trace_frames",
    "watch_grid",
    "add_reglog_command",
    "add_wav_command",
    "aligned_match",
    "apply_roms",
    "attack_decay",
    "byte_range",
    "cadence_from_latch",
    "cadence_info",
    "host_cadence",
    "InterruptHost",
    "InterruptPlayer",
    "TunePlayer",
    "check",
    "cycles_per_frame_for_flags",
    "default_device",
    "default_rom_cache",
    "default_cache",
    "default_tune_cache",
    "detect_playroutine",
    "Located",
    "Rejection",
    "Strategy",
    "locate",
    "variant_facet",
    "disassemble",
    "init_diff",
    "init_effects",
    "subtune_selection",
    "discover_formats",
    "find_format",
    "editor_io",
    "entry_labels",
    "fetch_archive_member",
    "fetch_disk",
    "fetch_prgs",
    "fetch_rom",
    "fetch_tune",
    "fetch_verified",
    "ChainError",
    "RoutineChain",
    "called_x_values",
    "follow_jmp",
    "code_match_at",
    "track_x",
    "walk_calls",
    "find_code_all",
    "find_code_first",
    "Facet",
    "FacetRegistry",
    "Finding",
    "Variant",
    "on_off_detector",
    "pattern_detector",
    "probe_detector",
    "reference_detector",
    "find_register_stores",
    "frame_writes",
    "frames_to_seconds",
    "gather_tune_relpaths",
    "grid_from_calls",
    "grid_from_writes",
    "image_after_init",
    "is_jmp_vector",
    "is_ntsc",
    "is_rsid",
    "locate_note_freq",
    "make_oracle_fixtures",
    "make_package_errors",
    "make_tune_fixtures",
    "mos6502",
    "native_decrunch",
    "notefreq",
    "observe_data_access",
    "oracle_grid",
    "parse_prg",
    "playroutine_cadence",
    "place_tune",
    "power_on_ram",
    "psid_image",
    "psid_init_bank",
    "psid_play_bank",
    "psid_speed",
    "psid_songs",
    "print_info",
    "ram_pattern",
    "read_bytes",
    "read_d64",
    "read_reglog",
    "read_sidtrace",
    "cached_sidtrace",
    "play_seconds",
    "render_seconds",
    "sidtrace_calls",
    "handler_sources",
    "play_source",
    "raise_cycles",
    "read_sidwr",
    "recognize_format",
    "start_subtune",
    "register_grid",
    "register_writes_from_player",
    "registers",
    "render_player_samples",
    "render_player_wav",
    "render_samples",
    "render_wav",
    "resolve_device",
    "resolve_entry_points",
    "resolve_rom",
    "resolve_tune",
    "rom_image",
    "roms_available",
    "run_cli",
    "run_init",
    "run_sidtrace",
    "run_to_rts",
    "run_until",
    "seconds_to_frames",
    "set_iomap",
    "speed_cia",
    "sidtrace_cadence",
    "sidtrace_grid",
    "sustain_release",
    "sys_addr",
    "trace_init",
    "trace_init_argument",
    "init_arguments",
    "layout_chains",
    "minimise",
    "number_chains",
    "editor_replay",
    "ram_image",
    "run_editor",
    "CANONICAL",
    "wire_mpu",
    "write_reglog",
    "Block",
    "NormInsn",
    "ROW_FIELDS",
    "Signature",
    "build_signature",
    "cluster",
    "diff_signatures",
    "format_diff",
    "nearest_ref",
    "variants",
    "Divergence",
    "PyTrace",
    "assert_matches",
    "IncompleteComparison",
    "calls_per_second",
    "read_songlengths",
    "song_calls",
    "song_calls_all",
    "song_frames",
    "song_length",
    "whole_song",
    "assert_oracle_match",
    "cpu_history",
    "explain_divergence",
    "Side",
    "cpu_side",
    "explain_cell",
    "python_side",
    "explain_state",
]


def _exports():
    """``{name: (module, attr)}`` of the imports under ``TYPE_CHECKING`` above; ``attr``
    None for a submodule."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    guard = next(n for n in tree.body if isinstance(n, ast.If))
    out = {}
    for node in guard.body:
        for alias in node.names:
            pair = (node.module, alias.name) if node.module else (alias.name, None)
            out[alias.asname or alias.name] = pair
    return out


_EXPORTS = _exports()
#: Functions named like the submodule defining them: the function wins, as it would
#: had the package imported it.
_SHADOWED = frozenset(n for n, (m, a) in _EXPORTS.items() if n == m and a)


def _load(name):
    module, attr = _EXPORTS[name]
    value = importlib.import_module(f".{module}", __name__)
    return value if attr is None else getattr(value, attr)


def __getattr__(name):
    """Import the submodule that defines ``name`` on first use."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _load(name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


class _Package(types.ModuleType):
    """The package, with :data:`_SHADOWED` names resolving to their functions."""

    def __getattribute__(self, name):
        if name in _SHADOWED:
            return _load(name)
        return super().__getattribute__(name)


sys.modules[__name__].__class__ = _Package
