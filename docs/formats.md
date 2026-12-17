# Format hooks: grammar listings and semantic equivalence

A format package registers a `SidFormat` (`pysidtracker.formats`). Besides
`parser` and `player`, two optional hooks give every format the same
inspection commands in the main `pysidtracker` CLI.

| field | type | backs |
|-------|------|-------|
| `grammar` | `ByteGrammar` | `pysidtracker grammar` |
| `streams` | `model -> Iterable[(name, model, rule)]` | `pysidtracker grammar` |
| `canonical` | `model -> str` | `pysidtracker equiv`, the `canonical` snapshot probe |
| `spec` | `model -> SpecBinding` | `SidFormat.spec_player` |

```python
SidFormat(
    "mytracker", MyParser(), MyPlayer,
    grammar=GRAMMAR,
    streams=lambda song: [(f"pattern {i}", p, "pattern") for i, p in enumerate(song.patterns)],
    canonical=lambda song: str(Tune.from_song(song).canonical()),
)
```

## `grammar`

```bash
pysidtracker grammar SONG [--subtune N] [--format NAME]
```

prints `SidFormat.listing(model)`, the `ByteGrammar.listing` of the model's
streams ([bytegrammar.md](bytegrammar.md)). `--format` is an installed format
name, a `module:attr` naming a `SidFormat` (or a factory of one), or `auto`
(the format recognising the tune). A format without `grammar` and `streams`
fails with `error: format 'NAME' has no byte grammar`. A format's own
contributed command of the same name is shadowed by the shared one.

## `canonical` and `equiv`

`canonical(model)` is a text form of what the model plays, equal for two models
exactly when they play the same: unreachable data dropped, indistinguishable
table rows merged (`automaton.minimise`, [automaton.md](automaton.md)) and
everything renumbered by first use.

```bash
pysidtracker equiv A B [--subtune N] [--format NAME]
```

exits 0, silently, when both tunes' canonical texts are equal, else prints
their unified diff and exits 1. `--subtune` defaults to each tune's start song.
`SidFormat.canonical_text(model)` raises `SidFormatError` without the hook.

`SidFormat.snapshot_probes()` is `probes` plus, when the hook is set and
`probes` names no `canonical`, the UTF-8 canonical text as the `canonical`
probe, so `pysidtracker snapshot` records it for every tune.

## `spec`

`spec(model)` returns a `SpecBinding(spec, bind, image, entries=None, subtune=0,
psid=True, sid=None)`: the format's [playspec](playspec.md), its `bind(view, entry)` binder
(a binding dict, or `(variant, binding)`), the model's own tune `image` and
optionally `entries(view)`, the modelled entries.

`SidFormat.spec_player(model, *, notes=None, **kwargs)` builds the `SpecPlayer` of
the model from it (load, init and play addresses from `model_metadata`) and raises
`SidFormatError` without the hook. `sid` is the tune's container, the original `.sid`
(`bytes` or `SidImage`): the player is built with `sid=` (a play-address-0 tune runs
its real header on `InterruptPlayer`), `clock="PAL"`/`"NTSC"`, `ntsc=` and
`sid_model=` from the header flags, as the format's own player does; without it
nothing is derived. `kwargs` go to `SpecPlayer` and override the derived values.
`notes` is a clock in Hz: the player then answers every read of a table the spec
declares with `notes(...)` by the standard equal-tempered word
([Standard notes](playspec.md#standard-notes)); `notes=True` is the tune's clock
(`vagrant_moses.memmap` `PAL.clock_hz` or `NTSC.clock_hz` by the header flags; PAL
without a `sid`).
