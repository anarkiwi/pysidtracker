# playspec: playroutines as synchronous state machines

`pysidtracker.playspec` is a textual DSL that states a SID playroutine
losslessly as communicating extended finite state machines over memory-mapped
cells, plus its toolchain:

| Stage | API | CLI (`pysidtracker playspec ...`) |
|---|---|---|
| Parse (Lark, `playspec.lark`), derive variants | `parse(text, resolve)`, `load(path)`, `derive` | |
| Static checks + bind + lower to IR | `elaborate(spec, binding)` | `check SPEC [--binding JSON]` |
| Concrete execution (compiled Python, or [native](native-spec.md)) | `compile_program`, `run`, `SpecPlayer` | `python`, `run TUNE --binder mod:attr` |
| SMT transition relation, bounded checking | `smt.transition`, `smt.bmc` | `bmc SPEC --binding JSON --frames N` |
| Translation validation against 6502 code | `tv.validate`, `tv.replay` | `tv TUNE --binder ... --routine ... --pc ...` |
| Replace `native` hooks with spec statements | `unnative`, `equivalent` | `unnative SPEC TUNE --binder ... -o OUT` |
| Reschedule SID writes into a canonical order, emit and prove | `outorder.reorder`, `emit.emit`, `outproof.prove` | `reorder TUNES... [--order ORDER] [--prove MS] [--emit OUT]` |
| Measure where a spec's complexity is, over tunes | `complexity.analyse`, `cover`, `report` | `complexity SPEC [TUNES...] [--root DIR] [--diff OLD] [--out JSON]` |

pysidtracker ships the language and tooling only. Specs of particular players
belong to their format packages, which bind a spec to a build's layout and run it
with `SpecPlayer`. A build that differs from a spec in a few statements is a
[variant](#variants) that `extends` it, not a copy.

## Model

A play call is one synchronous instant. The `schedule` fixes the order in which
machine instances step within it. A machine sees memory as the instances before
it in the schedule left it: voice 0's stores are visible to voice 1 in the same
call. Signals are frame-local values with a default, used for instant
communication. A signal read by an instance other than its owner must follow the
owner in the schedule; the checker enforces this causality rule.

```
machine clock {
  signal row: bool = false;
  step { tempo -= 1; if neg(tempo) { tempo := tempo_reload; row := true; } }
}
machine voice[x in 0..3] {
  cell dur: u8 @ L.dur + x;                                   // private per instance
  control phase on note_ctl mask 0x40 { fresh = 0x00, held = 0x40 }
  step { if clock.row { dur -= 1; if neg(dur) { parse(); return; } } output(); }
  ...
}
schedule {
  clock;
  if clock.row { voice[0]; voice[1]; voice[2]; } else { for v in L.output_voices { voice[v]; } }
}
```

### Declarations

- `layout { names: addr|byte|flag|list; }` declares the binding a spec is
  elaborated against, written `L.name`: typically a format package's discovered
  layout of one player build.
- `cell n: T @ place [attrs];`:
  - `T` is `u8`, `u16`, `u8[n]` or `ptr[n]`.
  - `place` is an address expression, or `(lo, hi)` for split word tables.
  - Top-level cells are shared; cells inside a machine are private per instance.
  - Attributes:
    - `ro`: a song table; any store into it is an error.
    - `out`: SID registers.
    - `operand`: the cell lives in an instruction operand (self-modified code).
    - `scratch`: excluded from translation-validation comparison.
    - `latched`: a reader must not follow another instance's store in the same call.
    - `volatile`: an input register whose value comes from outside the spec (voice 3's
      `$D41B`/`$D41C`, a raster poll). Each read is a separate read of memory that is
      never folded, shared or reordered; a store to it is an error. The spec says
      nothing about *when* in the call the read happens (see "Volatile inputs").
    - `per_proc`: for a partly relocated player whose routines address the cell at different places. A proc `P` accesses the cell at its place with `L.<cell>` read as the binding's `<cell>@P` when that field exists (the rest of the place expression is unchanged), else at the cell's own place. Without such fields the program is unchanged.
    - `notes(lo|hi|word, K)`: the `ro` table holds the native note table; index `i` means standard note `i + K` (`K` a static, possibly negative). `lo`/`hi` mark a `u8[n]` as the low/high byte of the note word, `word` a `u16[n]`/`ptr[n]` as the whole word. Cells aliasing one table may declare different `K`.
- `state n: T[len] [ro] [notes(part, K)] = L.list;` declares an [array state](#array-states): song
  data the binder lays out as a list, indexed at run time.
- `machine m [x in a..b] { cell/signal/control/proc/step }` declares a machine
  and its instances; `x` is the static instance index.
- `control c [on cell mask M] { s = v, ... }` declares control states. With
  `on cell mask M` they are bits of a memory cell (`in c { s => {...} }`,
  `goto s`); without it they are a hidden persistent variable.
- `proc f(a: u8, s: stream) -> u8 { ... }` declares a procedure. Procedures are
  not recursive, `return` is allowed, and streams pass by reference.
- `schedule { ... }` lists the intra-frame order: instances, `if` on statics or
  signals, and `for` over a range or an `L.list`.
- `invariant name: expr;` and `assume expr;` state properties for bounded
  checking. `old(e)` reads frame-start memory.

### Statements and expressions

- **Statements:**
  - `:=` and compound assignment (`+= -= &= |= ^= <<= >>=`).
  - `let`.
  - `if`/`elif`/`else`.
  - `match e { arm... [_ => body] }` dispatches on one value (see [match](#match)).
  - `while c bound N`: running past the bound is a runtime error and a proof obligation.
  - Static `for`, `in`, `goto`, `assert`.
  - `native addr(a = e, x = e, y = e) resumes pc;` runs the tune's own 6502 code (a documented hook a rip patches) from `addr` with those registers (each optional). If the code reaches `pc` the spec carries on with the registers restored; if the call returns first, the CPU has finished it and the spec's call ends. It needs a `SpecPlayer` (`run` raises) and is opaque to `check` and `tv`, which refuse it.
  - `name: stmt` labels a statement and `{ ... }` groups statements without opening a scope; both are places a [variant](#variants) can `patch`.
  - `finish;` ends the whole play call: the rest of the schedule is skipped and the player returns to its caller.
  - `stream s = base @ cursor [grammar "mod:attr:rule" [if cond] {, "mod:attr:rule" [if cond]}]`: the first rule whose static `cond` (e.g. `L.extended`) holds, an arm without `if` always holding, so a layout can pick the rule per build; read with `let v = next s;`, `s[k]` (relative to the cursor) and `s.pos`.
  - `stream s in rows = start @ cursor [grammar ...]` reads the `ro` byte [array state](#array-states)
    `rows` from index `start` (16-bit) in place of memory; the cursor, `next`, `s[k]` and `s.pos` are unchanged.
- **Arithmetic:**
  - Exact 8/16-bit wraparound. Untyped literals take the other operand's width; u8 widens to u16 implicitly.
  - Narrowing is a width error (use `lo()`/`hi()`).
  - Comparisons are unsigned. Precedence is Python's: comparisons bind below bitwise operators.
  - `/` and `%` take static operands only.
- **Builtins:**
  - Bytes and words: `lo hi word u8 u16 sx zp`.
  - Flags and carries: `neg` (bit 7), `carry(a, b[, cin])`, `borrow(a, b[, cin])`.
  - Signed compares: `slt sle sgt sge`.
  - Bits and rotates: `bit rol ror`.
  - `ite`, `ind(zp, y)` (`(zp),Y` with zero-page pointer wrap and 8-bit index).
  - Statics: `len`, `member`.
  - Memory: `mem[a]`, `mem16[a]`.
  - Entry registers: `cpu.a/x/y/c/z/n/v/d/i`.

### match

```
match n {
  1 => wfghost := wave | 2;                  // one value, one statement
  2, 3 => { a := 0; b += 1; }                // a list of values, a block
  5..9 => c := 1;                            // an inclusive range
  0x0D if L.detune => detuner := v << 3;     // static guard on a build flag
  _ => { ngateof(); }                        // optional default, last
}
```

The first matching arm runs. An arm body is a block or one of `:=`/compound assignment, a call, `return`, `finish`, `goto`. A guard (`if cond`) is evaluated after the value matches and is meant for build flags, so an arm whose guard is false at bind time disappears. A value that is not a plain name or literal is evaluated once, into a hidden local. `match` is syntax over the `if`/`elif` chain `n == 1`, `n == 2 || n == 3`, `n >= 5 && n <= 9`, `n == 0x0D && L.detune`, so the IR, native code, `emit` and proofs are those of that chain; `emit` prints the chain.

### Memory semantics

Every cell read and write goes to memory at its bound address. Aliasing in rips,
operands the player rewrites, and the power-on/post-init RAM all behave as on the
C64. An indexed cell `t[i]` is `mem[base + zext(i)]` with 16-bit wrap; stream
cursors and `zp()` wrap at 8 bits. Streams read live memory, so the grammar named
on a stream is a static view only: `SpecPlayer(..., validate=True)` parses each
opened stream with that `ByteGrammar` and reports malformed data in
`player.validator.failures()`. A stream over an array is parsed from its items, keyed
`("mod:attr:rule in rows", start)`; a tail the array cuts short does not parse.

### Static checks

`elaborate` raises one `SpecError` listing every diagnostic:
- undefined names (cells, layout fields, procs, states, machines);
- width errors;
- stores to `ro` cells;
- causality: a foreign signal read before its owner runs, a signal written by
  another machine, or a `latched` cell read after another instance's store;
- recursion, unreachable code, `old()` outside an invariant, and misplaced
  value-returning calls;
- a `let`, proc parameter or `state` that nothing reads, judged on the spec as written
  with every `build` branch included (storing to an array state reads nothing of it);
- an array state's initial items that do not match its length or fit its type, a static index
  past its items, a store to a `ro` array.

With a binding it also rejects private cells shared by two instances, and lists
writable cells aliasing read-only tables in `Program.notes`.

## Events and objects

A player is mostly counters that wrap, tables and streams read a row at a time, and values that ramp. A spec declares those as **objects**, each stating what it does when an **event**
happens, instead of writing the cursor, counter and carry arithmetic in procs. Objects stay
typed through the IR, both executors, the simplifier and the solver
([In the toolchain](#objects-in-the-toolchain)).

### Events

`frame` is the play call. Under it are `tick`, `row`, and below `row` `note`, `legato` and
`instrument`. `event name: parent;` adds one below an existing event.

| Statement | Effect |
|---|---|
| `fire e;` | runs the reactions to `e` of every visible object and handler, in declaration order: the top-level ones, then those of the machine instance that fires |
| `fire e { ... }` | states the reactions by hand: the block runs and nothing else reacts |
| `react obj on e(operands) [-> flag];` | one reaction of `obj`, with its operands given; `flag` (a `bool` variable) receives whether it wrapped |
| `handler name on e, f { ... }` | statements that run, in declaration order among the objects, when `e` or `f` fires; the glue between objects |

A reaction names an event exactly: a firing of `note` reaches `on note`, not `on row`; a
reaction lists several events as `on note, legato`. The hierarchy bounds the cascade: a counter
that wraps fires an event strictly below every event it counts, so a firing always ends. Operand
expressions and handlers are lowered where they run, in the firing instance, so `x` is the index
of the voice that fires.

### counter

```
counter name: cell {
  on frame -= 1;          // or += k; the step k is a positive constant
  on note reset;          // loads the reload value
  reload e;               // the value a wrap and a reset load (default 0)
  wrap [at e | when c] [-> event]; // up: wraps when the new value exceeds e; down: when it borrows
}
```

`wrap when c` tests the condition `c` against the value before the step (it reads the counter's
cell as it stands) instead of a limit: `wrap when spdcnt == tempo || spdcnt == 0` wraps whatever
the compare of the player decides, and the reload is stored in place of the stepped value.

`cell` is a `u8` or `u16`. `+= k` stores `v + k` and wraps when that exceeds the limit (default:
the cell's maximum); `-= k` stores `v - k` and wraps when `v < k`. A wrap loads the reload value
instead and fires the `wrap` event.

The tempo countdown of the first example, `tempo -= 1; if neg(tempo) { tempo := reload; row :=
true; }`, is `examples/events/tempo.play`:

```
counter countdown: tempo { on frame -= 1; reload speed; wrap -> row; }
counter played: rows { on row += 1; }
machine clock { step { fire frame; } }
```

### cursor

One object reads tables and streams a row at a time. Rows are decoded by a `match` on the first
byte `c0`; the bytes of a row are `c0`, `c1`, ... (`c0 & 0x7f`, `c0 << 4`, `(c1 & 0x0f) >> 2` are
the operand forms).

```
cursor name {
  table @ base [, base ...] [width w];  // interleaved rows (one base) or columns (several)
  table rows [, rows ...] [width w];    // the same over ro array states, in place of memory
  pos cell; [count cell;] [run cell;] [ret cell;] [values v0, v1;] [start e;]
  advance post|pre;                     // default post
  on frame step; on note reset; [on tick settle;]
  [wrap -> event;]                      // the event a step's flag fires
  match c0 {
    lo[..hi][, ...] [if static] [when test && ...] => row [then v = op, ...];
    _ => row;                           // last: every other byte
  }
}
```

| Row | Effect |
|---|---|
| `value(v = op, v.hi = op, ...) [take n]` | assigns, advances `n` bytes (default `width`) |
| `hold(op)` | counts `count` up to `op`, then advances; the flag is 1 on that step |
| `sweep(into=v, count=op, step=op [, frac=n])` | like `hold`, adding the signed `step` to `v` each step; `v` may be a `u16` and with `frac` its low byte holds the fraction; `into=v.lo` or `v.hi` sweeps one byte lane of a word, carrying nowhere; `into=v.hi` with `frac=n` is `into=v` with `frac=n`, so `frac=ite(L.fine, 3, 0)` picks the fine or the coarse sweep |
| `jump(op) [hold lo..hi] [as c0]` | loads `pos` and decodes there in the same step; a jump to itself stays; `hold` stops at a target whose first byte is in the range; `as` decodes the target as another first byte |
| `call(op)` / `return` | `call` saves the next row in `ret` and jumps; `return` jumps to `ret` |
| `run(base)` | a run of `c0 - base + 1` empty rows (every byte reads 0): the rows after the first count `run` down and leave `pos` where it is; `then` items apply to each empty row |
| `stop` | `pos` stays on the row, flag 1; so does a byte no arm matches |
| `end [take n]` | advances, flag 1 |

- **Arrays.** `table rows width 3;` reads the `ro` byte array state `rows` instead of memory:
  column `j` of the row at `pos` is item `pos + j` (one array and a `width`), or one array per
  column (`table lo, hi;`); `table rows @ first[ins] width 3;` adds a base index to every column,
  so `pos`, `start` and `jump`/`call` targets count from the slice that starts at `first[ins]`, as
  they do from the address of `table @ base`. Every `cursor.cN` read, `jump` and `hold` check reads the array too. A
  read past its items is a `SpecRuntimeError`, so the binder ends the list with the `width - 1`
  bytes a last row's decode reads. `start` and the `react` operands are indexes, so
  `start first[inst]` starts each instrument at its own row.
- **Stream arrays.** `stream in rows @ start [grammar ...];` reads the `ro` byte array `rows` in
  place of memory: the stream's byte `k` is item `start + k`, `start` an index (any expression a
  `stream @ base` takes, e.g. `first[curptn]`). Fields, runs, `next`, `last` and `grammar` behave as
  over memory. A row's decode reads as many bytes as the cursor has fields, so a read past the
  items is a `SpecRuntimeError`, so the binder pads each slice by one byte less than the cursor has fields.
- **Shared tail.** `match c0 { ... } then v = e, ...;` appends the `then` items to the `then` of
  every arm that has one (`value`, `hold`, `sweep`, `end`, `run`); `stop`, `return`, `jump` and
  `call` take none.
- **Steps.** A step decodes at most 256 rows (`SpecRuntimeError` after that). The flag is the
  carry a `-> flag` reaction receives: the carry of the sweep addition (0 with `frac`), 1 at the
  end of a `hold` or `sweep`, at a `stop` and an `end`, a `jump`'s `target >= pos`, else 0.
- **Advance.** With `post`, `pos` is the next row to read. With `pre`, `pos` rests on the last byte
  of the row read, a step first moves one byte on (unless a `run` is pending) and `reset` loads
  `start - 1`; a `settle` reaction takes that byte instead, for a player that moves on at a later
  tick. `hold` and `sweep` need `post`.
- **Conditions.** `if e` on an arm or a `then` item is a static test of the binding (`L.flag`); a
  false one drops it. `when` tests row bytes (`c1 == 3`, `neg(c1)`, `bit(c1, n)`, `(c2 & 0xf0) !=
  0x80`) and `&&` joins them; an item `v = op when test` assigns only if the test holds.
- **Values.** `v.hi` and `v.lo` assign one byte of a word. The `count` cell can be assigned in
  `then`. Value cells are collected from the rows; `values` fixes their order.
- **Streams.** `stream @ base [grammar "m:a:r" [if e], ...];` in place of `table` reads a
  byte stream instead: `pos cell [last];`, `on row next;`, `run lo..hi base b -> cell;` and
  `field f [when cond] [-> cell = op [when test], ...];`. Fields chain into arms whose `when`
  tests the previous byte and `last` is `advance pre` with a `settle` reaction.
- **Reads.** `cursor.c0`, `cursor.c1`, ... read the bytes of the row at the cursor's position,
  the row its next step decodes (`cursor.ahead` is `cursor.c0`); `cursor.idle` is whether no run
  is pending.

The pulse table of `examples/events/pulse-filter.play`:

```
cursor pulse {
  table @ L.pulse_table width 3;
  pos pwpos; count pwcnt; start start_pulse;
  on frame step; on note reset;
  match c0 {
    0x00..0x7f => sweep(into=pw, count=c0, step=c1);
    0x80..0xfd => value(pw.hi = c0 & 0x7f, pw.lo = c1);
    0xfe       => jump(c1);
    0xff       => stop;
  }
}
```

replaces a proc that decodes the row, compares the sweep counter, adds the sign-extended step to
the low byte, carries into the high byte by hand, follows jumps and writes the position back.
`tests/test_playspec_event_examples.py` checks it against that proc on random tables.
`examples/events/pattern-cursor.play` is the stream form: an orderlist cursor chooses the pattern a
second cursor reads.

### accum

```
accum name: cell {            // cell is a u8 or u16
  step e;                     // the amount per step (default 1)
  dir cell;                   // the direction of a triangle, 0 up
  on frame ramp;              // cell += step; the flag is the carry out
  on frame ramp to e then stop; // moves toward e by step and holds there; the flag is the arrival
  on frame triangle;          // adds step going up, subtracts going down
  on turn flip;               // reverses the direction
  [-> event]                  // the event the flag fires
}
```

A triangle is an `accum` stepping on `frame` and a `counter` whose wrap fires the event the
accumulator flips on: `counter half: beat { on frame += 1; wrap at 3 -> turn; }` with `on turn flip;`.

### Bit fields

`cell ad: u8 @ A { hi: 4..7, lo: 0..3 };` names bit ranges of a cell. `ad.hi` reads the range
right-aligned and `ad.hi := v` stores `(ad & ~mask) | ((v & field mask) << low)`; `+=` and the like
read then write the field, and `arr[i].flag` addresses a field of a cell array. A range is `lo..hi`
or one bit, within the cell's width. A field the cell does not declare is the
[nibble](#nibble-fields) `.hi`/`.lo`. Bit fields are syntax over shifts and masks.

### Tables

```
table voices @ L.base stride 7 { freq: u16; ctrl: u8; ad: u8 @ 5; }   // voices[i].freq
table pattern via ptrs stride 3 [offset L.reloc] { note: u8; fx: u8 @ 2; }
```

`t[i].f` is the field `f` of row `i`, at `base + i * stride + offset of f` (fields follow one
another unless `@` places them; `u16` is little-endian), readable and a target. With `via`, the
base is held in data: a `u16` cell holds the one sub-table (`t[r].f`, so assigning the cell rebinds
the table), a `u16` array a table of tables, an index choosing the sub-table: `pattern[p][r].f`.
`offset` is a layout expression added to the pointer, so pointer relocation is in the binding. A
table is syntax over `mem[...]`. `table name in rows stride n { ... }` reads the `ro` byte array
state `rows` instead: `name[i].f` is item `i * n + offset of f` of the array (little-endian for a
`u16` field), a read-only table with no base address; see [array states](#array-states).
`table name in rows via start stride n { ... }` adds a start index held in data: `name[i].f` is item
`start + i * n + offset of f`, `start` a `u8`/`u16` state or cell (a per-voice orderlist is a state
of each voice), or a `u8`/`u16` array of start indexes, `name[p][i].f`.

Words that start a declaration (`counter`, `owner`, `accum`, `cursor`, `event`, `fire`, `handler`,
`latch`, `output`, `record`, `signal`, `state`, `stream`, `table`, `view`, `control`) and `match` are
keywords only where an identifier follows them (`match`: an expression); anywhere else they are
ordinary names for cells, procs, lets and states (`syntax.SOFT`).

### State

`state name: type = initial;` is a variable the spec owns, kept from call to call at no address:
at the top level one for the whole player, in a machine one per instance. It is the player's
state that has no meaning as memory (which instrument was last used, a running count), where a
`cell` is state the tune's data or the chip places. Both executors and the native core keep it.
A `u8`/`u16` state serves everywhere a scalar cell does: an object's position, count or values
(each byte a lane of the variable), the pointer of a `via` table, and another instance's member
(`voice[v].n`, `voice[v].n := e`). Its initial value is static, so a player's variables start
from what its init left by way of the binding: `state seqpos: u8 = L.init_seqpos[x];` reads item
`x` of the layout list `init_seqpos` (`L.list[i]` takes a static index; [array states](#array-states) index at run time).

State belongs to the tune, not to an entry: a `SpecPlayer` keeps one value per state and hidden
`control`, keyed by its declaration (`name`, or `machine[i].name` for a machine's; `Program.keys`),
and every entry's program, Python or native, reads and sets that one value. A state set by one
entry is read by the next call of another. `SpecPlayer.state(name)` and `set_state(name, value)`
read and set it by that key once the entry that declares it has run.

### Array states

```
state rows:  u8[] ro = L.rows;        // song data: read-only, length from the list
state first: u8[8] ro = L.first;      // the length is checked against the list
state hist:  u8[4]  = 0;              // spec-owned: every element starts as 0
state seen:  u8[3]  = [1, 2, 3];      // a literal list
state pitch: u16[] ro notes(word, -24) = L.pitch;   // the native note table, one word per index
```

An array state is a list the spec indexes at run time, `rows[i]` (any 8- or 16-bit expression),
where `L.list[i]` takes only a static index. It is how a binder hands song data to a spec without
the spec doing pointer arithmetic: the binder lays instruments, patterns and the wave, pulse and
filter rows of an instrument out as index-addressed lists and never interprets a byte, while the
encoding stays in the spec. Jagged data is a flat array plus a list of start indexes
(`rows[first[inst] + k]`); nested lists are not part of the language.

- **Notes.** `notes(lo|hi|word, K)` on a `ro` array (`word` of a `u16`, `lo`/`hi` of a `u8`) says
  item `i` is the native table's word (or its byte) for standard note `i + K`. Elaborated with a
  standard clock, the array holds the standard table instead, as a `notes` cell reads.
- **Length.** `[n]` is a layout or constant expression and must equal the list's length; `[]` takes it
  from the list. `len(rows)` is static. A mutable array may start every element as one static
  value (`= 0`) and then needs `[n]`.
- **Items** are static, of the element type `u8`..`u16`; one that does not fit is an error.
- **`ro`.** The array is constant data: a store is an error and the lowered program reads it
  through one constant table (`lut`), so `outorder.reorder` and `outproof` treat a read as a pure
  function of its index. It is the qualifier `cell` already uses for song tables, trailing the
  type as it trails a cell's place. `table ... in rows [via start]`, `view ... in rows @ i`,
  `stream s in rows = start @ cursor` and `cursor { table rows ...` or `stream in rows @ start ... }`
  read a `ro` byte array in place of memory.
- **Mutable.** Without `ro` the array is spec-owned state, like a scalar `state`: `n` hidden
  variables kept from call to call (one set per machine instance), stored with `rows[i] := e`
  (and `+=`...) and read with `rows[i]`. A read is one `aget` over the elements, which keeps every
  element a visible dependency of the passes; a store with a run-time index is an assertion on the
  index followed by a binary `if` tree on it.
  `SpecPlayer.state("rows")` is the list of its elements and `set_state("rows", list)` sets
  them; `state("rows[2]")` is one element. A machine's is `machine[i].rows`.
- **Out of range.** An index past the items is never wrapped: a static one is an elaboration error
  (`rows[9] is past its 5 items`), a run-time one a `SpecRuntimeError`, on the Python executor and
  the native machine alike (the native frame bails and Python raises it). The solver reads an
  index past a table as an obligation of the bounded check (`smt.bmc`), so a spec that indexes with
  an unconstrained byte is reported. The binder is expected to size slices so it never happens.
- **Backends.** The native machine runs both forms with the instructions it already has (`Note`
  over the constant table) and one more (`VarX`, an indexed variable), and cursor columns read
  their table in place of memory; no program with arrays falls back to Python. `emit` writes a
  `ro` array as `state tab: u8[] ro = [...]` and a mutable one as `state a: u8[n] = [...]`, so
  emitted text elaborates to the same program (`emit.isomorphic`).

`examples/arrays/pattern-stream.play` lays every pattern end to end in one list, starts a stream
cursor at `pattern_first[curptn]` and reads each voice's orderlist with `table orderlist in
order_bytes via seqt`; `tests/test_playspec_stream_arrays.py` checks it against the same spec with
the patterns and orderlist in memory.

`examples/arrays/instrument-rows.play` lays every instrument's pulse rows end to end and starts a
`cursor` at `first[inst]`; `tests/test_playspec_arrays.py` checks it against the cursor over the
same rows in memory.

### Registers wider than a byte

`cell pw: u12 @ L.sid + 2;` is a 12-bit register over two bytes, the low byte then the low four
bits of the next; `cell fc: u11 @ (L.sid + 0x15 : 3, L.sid + 0x16);` takes `3` bits of its first
byte and the rest from the second. Types `u9`..`u15` read and assign the register's value, wrap at
its width and write only its bits; a write of some of its bits is an assignment of the value
(`fc := (fc & 7) | (top << 3)`). A record field may have such a type.

### Split tables

`cell ptrs: u16[3] @ (L.lo, L.hi);` is a table of words stored as a low-byte and a high-byte
table: `ptrs[i]` reads and assigns one `u16`. A `via` table reaches the sub-tables it points to.

### latch

`latch x := y on row [when c];` copies `y` into `x` when `row` fires: a handler of one assignment.
With an event chain (`counter ... wrap -> gate_on;`, `handler ... { fire gate_off; }`) it commits a
pending value or rebinds a pointer a table reads (`latch cur := next_ptr on gate_on;`), and a
`cursor`'s `on e reset` restarts it. `tests/test_playspec_abstractions.py` runs note, gate-off,
ticks, gate-on as such a chain.

### Instances

`machine voice[x in 0..3] { record slot @ L.w stride 7 { freq: u16; ctrl: u8; } ... }` is one
machine definition run for `x = 0, 1, 2`, each instance with its own `freq` and `ctrl` at `L.w +
7 * x + offset`, so a spec never writes `x * 7`. An [owner](#owner) cell shared by the instances
claims and releases on events: `owner filt: owner_id { id x + 1; none 0; on note claim when
gate[x] != 0; on legato release; }`, and `filt.mine` tests it.

### output

`output chip @ A order "ORDER";` declares the 25 register cells `chip` at `A` and the write order
`outorder.reorder(program)` uses when it is given none (`ORDER` as in [Output order](#output-order),
`segments(sr,ad,ctrl):4` included). `output chip @ G order "ORDER" copy to A;` binds the same
cells to a staging block `G`: the spec's stores go there and the call copies it to the SID at `A`
before every `finish` and at its end. Only the declaration differs, and `reorder` promotes the
staging copy as it does a ghost block.

### owner

`owner name: cell { id e; none e; on note claim [when e]; on legato release [when e]; }` is a cell
holding which instance owns a resource. `claim` stores `id` (default the machine instance index)
when `when` holds; `release` stores `none` (default `0xFF`) if the cell holds `id`. `name.mine`
tests that the cell holds this instance's `id`, `name.free` that it holds `none`; `owns(a, b)` is
the same test on two values.

### record

`record name @ base stride s { f: u8; g: u16 [@ offset]; }` in a machine gives each instance the
cells `f`, `g` at `base + x * s + offset` (fields follow one another unless `@` places them). It
replaces cells declared as `L.base + 7 * x + k`. Fields that follow one another are checked for
overlaps and the stride; a field placed with `@` may alias others or lie past the stride, as a
cell may (`record v @ 0 stride 7 { lo: u8 @ L.lo; w: u16 @ L.lo; }`).

### view

`view name @ pointer { field @ offset; ... }` names the bytes at fixed offsets from an address
held in a cell: `view instrument @ zp { ad @ 3; sr @ 4; }` makes `instrument.ad` the byte at
`zp + 3`, read through the pointer as it stands in the proc that reads it.


`view name in rows @ index { f @ k; }` names the bytes at fixed offsets from an index into the `ro`
byte array state `rows`: `name.f` is item `index + k`, read in the proc that reads it.

`view name via ptrs [offset e] { f @ k; }` reaches records through a pointer table: `name[i].f`
is the byte `k` past pointer `ptrs[i]` (plus `offset`, a layout expression, so relocation is in
the binding). It replaces loading a pointer into zero page and reading through it.
### Nibble fields

`x.hi` and `x.lo` are the high and low nibble of a `u8` cell, local or parameter, and
`view.field.hi` / `view.field.lo` those of a view field. Both are targets: `x.hi := v` stores
`(x & 0x0F) | ((v & 0x0F) << 4)`, `x.lo := v` stores `(x & 0xF0) | (v & 0x0F)`, and `+=` and
the like read then write the nibble. A nibble is syntax over `>> 4`, `& 0x0F` and the or of the
masked halves, so the IR, native code, `emit` and proofs are those of that arithmetic. A view
field is read through its pointer; it is not a target. `.hi` and `.lo` of a `u16` cell are its
bytes (`pw.hi` in a cursor); of a `u16` state, local or parameter they are its bytes too, read and
written (`x.hi := v` stores `word(lo(x), v)`, `x.lo := v` stores `word(v, hi(x))`); of any other
operand than a `u8` or `u16` an error.

### u16 cells

A `u16` cell is a word at adjacent bytes or at `(lo, hi)` addresses; reads and stores combine the
bytes, so `pw += sx(step)` carries into the high byte. A cursor's `sweep` and `v.hi`/`v.lo` use the
same cells.

### Objects in the toolchain

- **Elaboration.** Parsing and `elaborate` check the declarations (events, cells, ranges, operand
  forms) and bind them to `Program.objects` (`ir.Obj`: kind, byte addresses of each cell, the
  static structure, the reactions) and `Program.events`. `fire` becomes `("fire", event, body)`,
  a transparent block, whose body holds one `("obj", name, event, flag, operands, reads, writes,
  dynamic)` statement per reaction; a wrap becomes an `if` on `flag` around the cascaded `fire`.
  `ir.py` states the statements.
- **Execution.** `pyexec` calls the reaction functions of `objects.py`, the oracle. The native
  core (`crates/specvm-core/src/objects.rs`) steps the same reactions in Rust: the encoder pushes the
  operands and emits an `Obj` instruction naming a flat description; the stores, device reads and
  failures behave as those of any other statement. [native-spec.md](native-spec.md) has the checks.
- **Simplifier.** `outorder.reorder` flattens `fire` and leaves every `obj` statement as it is,
  with its operands simplified: its `reads` and `writes` keep the cells it touches out of
  promotion and fixing, a table at a computed address (`dynamic`) keeps every cell in memory, and
  an object that writes the SID is refused. `emit` writes each object back as a declaration with
  `react` statements; the emitted spec elaborates to the same program (`isomorphic` compares the
  objects too).
- **Solver.** `smt` treats a reaction as an uninterpreted, deterministic function of its
  operands and the bytes it may read: every byte it writes and its wrap flag are one function
  application each, the same for every call. `outproof.prove` therefore proves the code around
  objects; what an object does is not examined, and `bmc` properties over bytes an object writes
  can fail on counterexamples the object's real behaviour excludes.
- **Per-proc cells.** An object's cells and operands resolve as `per_proc` cells of a proc
  named like the object, and a handler's as those of a proc named like the handler; a `per_proc`
  cell placed at several layout fields (`(L.lo, L.hi)`) moves when any of them has a `<field>@<proc>`
  binding. `routine` of `elaborate` takes arguments, `voice[0].seq_fx(a)`: registers and flags
  by name, anything else as an expression over the instance (`smallfx(curfx2 >> 4, a)`).
- **Limits.** Rows carry at most 16 bytes, and operands are the forms above. An object cannot write the SID (state those stores).

## Variants

`spec v extends base;` makes `v` a variant: it starts as `base` and states only what
differs. `parse` derives it, so `elaborate`, `smt`, `tv` and `SpecPlayer` see one flat
spec. Every edit must apply exactly, or `parse` raises a `SpecError` listing each one
that does not.

| Item | Effect | Refused when |
|---|---|---|
| a plain declaration (`layout` field, `const`, `cell`, `proc`, `machine`, `invariant`, `assume`) | added | the base already has that name (a layout field of the same kind is allowed) |
| `override const/cell/proc/machine/invariant/schedule ...` | replaces the base's, in its place | the base has none of that kind and name |
| `extend machine m { ... }` | merges members into `m`: plain members are added, `override cell/signal/control/proc/step` replaces one, `patch` and `drop` act on its members | `m` does not exist |
| `patch p { replace l {...} before l {...} after l {...} }` | edits proc `p` (top-level, or a member or `step` inside `extend machine`) at the statement labelled `l` | `p` has no statement labelled `l`, or more than one |
| `drop n, ...;` | removes the declarations (or members) named | none or several have that name |

A base marks the places its variants differ with labels: `name: stmt`, at any depth
in a proc. A group `{ ... }` is a statement sequence that opens no scope, so a
replacement can bind `let`s that later statements use, and a label on a group covers
several statements. `replace` keeps the label on the new statements, so a variant of a
variant can edit the same place again; `before`/`after` insert next to it.

```
// player.play: the orderlist's end byte restarts the voice
spec player;
...
machine voice[x in 0..3] {
  proc orderwalk() {
    ...
    order_end: if ord[0] == L.order_end {
      ord.pos := L.order_restart;
    }
    ...
  }
}

// player_stop.play: a build whose end byte stops the voice instead
spec player_stop extends player;
cell stopped: u8 @ L.stopped;
layout { stopped: addr; }
extend machine voice {
  patch orderwalk {
    replace order_end {
      if ord[0] == L.order_end {
        stopped := 1;
        finish;
      }
    }
  }
}
```

`load(path)` reads a base from `NAME.play` in the same directory; `parse(text,
resolve)` takes a mapping or function from base name to `Spec`. Diagnostics give each
line as `spec:line` (`line player_stop:9: ...`). `Spec.sources` holds every spec in the
lineage by name.

**Choosing a variant per build.** `SpecPlayer`'s `bind(view, entry)` may return
`(variant, binding)` instead of a binding, so the code-shape probes that discover a
build's layout also choose which variant runs it. A format registers `bind` with its
spec through [`SidFormat.spec`](formats.md#spec).

What goes where:
- **The layout:** what a build moves. Addresses, operands, table sizes, and static flags that pick between expressions.
- **A variant:** what a build does differently. Other statements, procs or schedule, rather than an `L.flag` guarding both code paths in one spec.
- **`native`:** code the spec has not stated yet. [`unnative`](#removing-native-hooks) states it as a variant.

## SID writes

`SpecPlayer.writes` lists the SID writes `(register, value)` the spec's stores made in the last frame, in order: every play call of the frame, every write (one of the value the register holds too). A `native` block's and the tune's own code's writes are not among them.

## Volatile inputs

A `volatile` cell is an input of the call. The k-th read of volatile cells in a call
returns the k-th input, whatever the cycle:
- `SpecPlayer` reads it through the bus as any other cell. With `inputs=f`, `f(address)`
  supplies the value instead.
- `EmuPlayer(record_reads=addresses)` records `(address, value)` for each read its
  6502 code makes of those addresses in the last call (`reads`). Feeding those values to
  a `SpecPlayer`'s `inputs` compares the two players given the same inputs, so
  agreement does not depend on the cycle either reads at.
- Translation validation treats each read as a fresh input. The obligation is that the
  spec and the 6502 code read volatile addresses the same number of times, at the same
  addresses in the same order; there are no cycle terms. Reads on a path that is not
  taken do not count.

## Execution

The lowered IR is one structured program per call:
- each proc is lowered once per instance, stream arguments and set of instances
  already run, and called (`pysidtracker playspec python` emits one function per
  proc, named after it; the symbolic backends execute the body at each call);
- returns become guard flags;
- static choices and addresses fold per instance.

`pyexec` compiles it to a single Python function. `SpecPlayer` subclasses
`EmuPlayer`:
- It boots the tune's own init on the jennings host (power-on RAM, PAL flag, `$01` banking).
- Every play call then runs the spec on that memory. Reads go through the CPU's banked bus; stores go to RAM, with `$00`/`$01` also reaching the bus.
- When the play address is not the modelled entry, the tune's 6502 play routine runs and each call into an entry that `entries(view)` reports is trapped and run as the spec. One binding is kept per entry and banking, which handles play wrappers and several player instances.
- `play_frame`/`render_grid` produce the same forward-filled grid as every other player.

## Standard notes

A tracker's native frequency table differs from the equal-tempered one. A cell
declared `notes(part, K)` says which note each of its indexes means, so a player can
answer every read of it with the standard word instead, e.g.
`cell flo: u8[96] @ L.freq_lo ro notes(lo, -24);` for a table whose index 24 is C0.

`pysidtracker.notes.frequency(note, clock_hz)` is the word: `round(440 * 2 ** ((note -
57) / 12) * 2**24 / clock_hz)`, 0 where that rounds to 0 or exceeds 16 bits. Note 0 is
C0, 24 is C2, 57 is A4.

`SpecPlayer(..., notes=clock_hz)` (or `elaborate(..., standard=clock_hz)`) lowers each
read of a declared cell to a lookup op that `pyexec` compiles to a precomputed table
index. Any index is answered, past the native table's end included, and an index below C0
answers its note's word too. Memory is never written, so the data overrun indexes reach
is intact. Without `notes` the declaration changes nothing: `elaborate`, `pyexec`,
`smt`, `tv` and `unnative` see native memory. `smt` refuses a program lowered with
`standard`. `native` blocks and the tune's own 6502 code still read the native table,
as do `mem[]` reads.

A variant's `override cell` restates the declaration, so a variant that omits `notes`
leaves that cell native.

## Removing native hooks

`unnative(spec, binding, image, name=...)` returns a [variant](#variants) of `spec`
(default name `<spec>_stated`) that overrides each proc holding a `native` statement with
the statement replaced. `pysidtracker playspec unnative SPEC TUNE --binder ... -o OUT`
writes it, named after `OUT`'s stem, after checking it against the original. Keep it
beside `SPEC` so `load` finds the base.
- **Lift.** The hook's 6502 runs symbolically (`tv.Machine6502`) from `addr` with the
  `native` arguments as inputs, until it reaches `pc` (the spec carries on) or returns
  (the call ends).
- **Statements.** Each exit's memory is stated as `mem[a] := v` stores, with a `finish;`
  on the returning exit and an `if` between exits. Everything the hook reads is read
  into `let`s first, so the stores cannot change what the hook saw. The text replaces
  the `native` statement in its proc's source, so the proc's comments survive. A hook
  inside statements a `patch` put into a base's proc is refused.
- **Check.** `equivalent` plays both specs on the tune and compares every frame's SID
  registers and every byte outside the stack page; the CLI does this (`--frames`).
- **Refused.** A hook that reads a register or flag its arguments do not give it, shifts
  by a variable, stores into its own code, loops without a bound, or is never reached by
  the schedule. Registers a hook leaves for its caller and stack-page bytes are not
  modelled, as the spec models neither.

## Output order

`outorder.reorder(program, order, memory=...)` rewrites a bound program so each call
writes only the SID writes an order keeps, in that order. An order lists slots: `name` is
a register's last write in the call, `voice(...)` repeats a list per voice and
`interleave(...)` runs it register by register. A voice's `sr`, `ad` and `ctrl` also
have per-segment slots `name:k`, the one of the `k`-th last gate segment, and
`segments(sr,ad,ctrl):N` lists `N` segments of the three, oldest first. The default is
`fc_lo,fc_hi,res_filt,mode_vol,voice(segments(sr,ad,ctrl):4,freq_lo,freq_hi,pw_lo,pw_hi)`:
per voice, `sr,ad,ctrl` once per gate segment, then the rest.

A gate segment ends at a ctrl write that changes the gate or test bit from the call's
previous ctrl write (the call's first ctrl write always ends one). Its group is the
`sr` and `ad` written since the previous segment ended, then that ctrl write; a register
not written since is left out. What follows the last segment is the final group: the
`sr` and `ad` written since, then the last ctrl write if one followed the last segment.
The oldest segment is flushed first; the segment slots of `name:k` hold the last `N - 1`
segments and `name` the final group. A voice whose order has no segments writes each
register's last value.

The SID envelope generator stores the AD and SR nibbles on a write and reads them at a
rate-counter match or a state change, so the order of a frame's ctrl, AD and SR writes
changes neither the envelope nor the generator state (an exhaustive emulator test over
every state, level, AD and SR value, gate and test change and ordering of the three
writes found no difference). A frame commands of a voice's envelope its gate edges and the
AD and SR in force at each edge and at the frame's end; the writes between do not matter.
The test bit does not reach the envelope but resets the oscillator, so it ends a
segment as the gate does.

`outorder.kept(writes, slots, native)` is the definition above on the writes of one call.
A voice whose ctrl a path may store as many times as the order has segments (a loop,
sample playback by test-bit toggling) cannot be bounded: its `sr`, `ad` and `ctrl` stay
in place in the program's order (`Reordered.native`), before every other flush. "As many
times" counts gate and test edges, not stores: a store makes an edge unless its value is
the last one stored (no assignment or store to what it reads in between), or the gate
and test bits of both are known (`outorder.bits`, the bits a value has whatever the state:
constants, `&`, `|`, `^`, shifts, `ite`; a variable's from `known_bits`). A loop leaves
once its condition, a one-bit variable the body sets to a constant, is false, so a body
that stores only on the path that ends it edges once.

The transform:
1. **Inline** the procs and **nest** each lowered `return` guard into the arm of the
   branch that does not return. A proc with several call sites stays a proc when a call
   is smaller than its body (`outorder.outlined`: call sites times statements above
   their sum) and it cannot `finish` or run native code, the only things no flush can
   be placed around. Variables are global, so a call passes and returns by name; every
   later step runs on the body and on each proc once, and a call's effect is its proc's
   (`Effects`). Inlining lets the constants at a call site fold its body and unroll its
   loops, so when the procs kept leave registers `native`, the program is also
   scheduled with every proc inlined and the schedule with fewer `native` registers
   wins.
2. **Fix and unroll**: forward values (step 7) with each fixed-address read of a declared
   byte replaced by its byte in the bound `memory`, and each loop whose condition is then
   known unrolled, until no bounded store of the result reaches a byte so replaced (a
   relocated operand addressing the SID, a channel list walked from a table, become
   constants). A non-`ro` byte in an `observed` interval is never fixed.
3. **Promote** frame-local cells to variables: a constant-address cell no path reads
   before storing it in the call, outside the SID, volatile cells, `observed` intervals and
   bounded indexed accesses. Staging buffers written and copied out in the same call (a
   shadow register block, zero-page temporaries, self-modified operands used as scratch)
   become variables.
4. **Split** each bounded non-constant SID access (a voice offset held in a variable) into
   one constant-address access per register it may reach, and the access as before
   where it may reach none.
5. **Instrument** every SID store as an assignment of the register's output variable and
   written flag, and every SID read as the output variable where written. A store to a
   segmented voice's `sr` or `ad` assigns the final group's variable. A store to its
   `ctrl` whose gate or test bit differs from the last ctrl value (or the first) closes
   the segment: the closed groups shift back one, the final group's `sr` and `ad` become
   the newest closed group with that ctrl value, and the final group is cleared; otherwise
   it assigns the final group's ctrl. The last value stored and a stored flag serve reads.
   The `native` voices' stores are kept in place and set a flag.
6. **Place** each slot's flush, `if written: store(register, output)`, at the earliest
   statement boundary after which no store follows that assigns its variables (a ctrl
   store assigns every segment's) and the slots before it are flushed, inside an arm of
   a branch where that falls before the arm's end, and before each `finish`. The native
   stores come first: no slot flushes before the last one. Every path flushes every slot
   once, in order (`flush_order`).
7. **Forward** values: constants, copies and single-use expressions propagate to their
   uses under the conditions known to hold in each arm; at a join, a variable assigned in
   either arm becomes an `ite` on a snapshot of the condition. A call keeps the facts
   its proc cannot change. A second pass computes each subexpression that repeats enough
   to repay a variable (`(uses - 1) * (nodes - 1) > 2`, `shared_exprs`) once into a
   `cse_N` variable, for as long as nothing it reads is assigned or stored, and a third
   forwards the variables left with one use back.
8. **Eliminate** dead assignments and empty branches (a proc keeps what is live after any
   call of it, and an empty one is not called), and **declare**: each variable is
   zero-initialised at the head of its innermost enclosing block outside any loop body
   unless its first statement there assigns it. A variable a proc shares with its callers
   is declared by the body where a path may read it first (`exposure`).

An output variable left after step 8 is a buffer the order forces: its value depends on
state the call changes before the slot can be flushed, because a register earlier in the
order is stored later in the call, or the register is stored inside a loop the transform
cannot unroll (`Reordered.staged`). GoatTracker 2's AD and SR are the common case: the
new note's instrument writes them, a pattern row read later in the same call may change
the instrument before a hard restart rewrites them, and the AD slot must follow that
rewrite. `OrderError` refuses what cannot be rescheduled: `native` code and a store
through an unbounded pointer.

`emit.emit(program)` writes a reordered program as playspec source: one machine whose
step is the call and a top-level `proc name()` for each proc it keeps, the cells it names declared at their bound addresses (owner-qualified
names, `ro`, `volatile` and `notes(...)` kept), SID stores as `sid[V0_AD]` with a
`const` per register, and each variable `let`-declared at its first assignment (original
names without their lowering suffix, `out_<register>`/`wrote_<register>` for an output
and its flag, `cond` for a condition snapshot). Elaborating the text gives the program
back up to variable names (`emit.isomorphic`), with the binding or without.

Hidden controls (a `state`, a per-instance `state`, a hidden `control`) are written as
top-level `state name: type = default;` declarations of their width (`bool`, `u8`..`u16`) and
read and set by that name; an object whose locations are `Own` lanes binds to the state by
name. A variable a proc shares with its callers is a `state` too (`emit.stated`). Elaboration rejects a state nothing reads, so `emit.pruned` first removes the controls
no statement or object reads (and the assignments feeding only them, to a fixed point); such
a control cannot change memory or the SID.

`SpecPlayer(..., transform=f)` runs `f(program, view)` on each bound program, so a
format's player plays the reordered spec. `outorder.compare(make, order, frames)` plays
a tune both ways, the reordered side as its emitted spec elaborated again, and compares
the register grid and each call's writes against the kept writes of the original's;
`pysidtracker playspec reorder TUNES... [--prove MS] [--emit OUT]` does it over tunes
(`.sid` files or a `.csv` with a `path` column) with the installed formats, proves each
call (`--prove`, a per-query timeout) and writes the emitted specs.
`outorder.census(result)` lists what a reordered program still uses, the [object reactions](#events-and-objects) by kind among it.

`outorder.check(original, result)` states the claim as one solver query: from any
memory and control state, the reordered call writes the original's kept writes in order
(both logged into variables, native stores included, which a path bounds by its loops) and leaves the same memory and controls outside the SID and
the promoted cells. It closes for small programs only; `outproof.prove` proves the same
claim compositionally.

### Proving a reordered call

Write `P0` for the lowered call and `Pk` for the program after step `k`; `R` for `P0`
instrumented (step 5) with every slot flushed at its end and before each `finish`, which
defines the kept writes in canonical order. The theorem: from any memory and control
state satisfying the premises below, `P8` writes exactly `R`'s logged writes in order
and ends with the same memory outside the SID and the promoted cells, and the same
controls. `R`'s writes are `kept` of `P0`'s: for each voice, in order, the gate or test
edges of `P0`'s ctrl writes (a segment per edge, the last `N - 1` kept, at most that
many by the native rule) with the `sr` and `ad` in force at each and at the call's end,
and every other register's last value; so `P8` and `P0` command the same sequence of
gate edges with the same AD and SR at each edge and at the call's end, and leave the
same final value in every other register. A voice with native stores writes them as
`P0` does, in order. Premises: the fixed bytes hold their bound values, and no read through an
unbounded pointer reads a promoted cell or the SID.

The passes compose by transitivity; each is justified as follows.

- **Inline, nest, split, instrument, declare, hook removal and `mk` normalisation** are
  equivalences by the IR semantics. Procs share their variables, so a call is its body;
  a call kept as one is a statement whose effect (`Effects`: variables assigned, address
  intervals stored) is its proc's, whose body is rewritten by the same passes from no
  facts, and whose own `step` obligation is none (as for a branch, the frame rule on
  its effect is what lets the facts that survive it stand). A proc's stores are
  instrumented once, in its body; placement treats a call as one statement storing what
  its proc may.
  `nest` moves `if f {S}` into the arm of a preceding branch after which `f` is unknown,
  out of the arm that assigns `f` a constant making it false (its last assignment on
  every path of that arm). `split` replaces a store at `a` by
  `if a == c1 {store c1} elif ... else {store a}`. Instrumentation assigns each register's
  last value and flag; `R` writes them, which is the definition of the kept writes.
  `declare` assigns 0 before every occurrence of the variable, where its value is the
  call's initial 0.
- **Promotion** holds by the definite-store analysis `frame_local` computes: every read of
  a promoted cell follows a store to it on every path, so the variable holds what memory
  would, and the cell is dead at the call's end, so its final memory is not part of the
  claim. Bounded indexed accesses that may reach a cell exclude it; the pointer premise
  covers unbounded reads.
- **Placement** holds by two structural checks `prove` repeats on `P6`. `flush_order`:
  every path flushes every slot exactly once, in canonical order (paths through both
  arms of every branch, a superset of the feasible ones). `flushed_last`: no statement
  after a slot's flush assigns its output or flag on any path that reaches the end
  without `finish`. A flush therefore writes the values `R` writes, in `R`'s order, and
  flushes write only the SID.
- **Forwarding** (steps 2 and 7) holds by local obligations the pass records, each one
  solver query over a fresh state (free memory, free variables) at one program point.
  The pass keeps a set of facts at every point: `v == e` for a forwarded variable, and
  `c == true/false` for a condition known in an arm. The obligations:
  - `step`: assuming the facts before a statement, the original statement and its
    rewritten form leave equal memory and variables, and the facts after it hold.
  - `cond`: assuming the facts, a branch or loop condition equals its rewritten form, or
    the constant that drops the branch or unrolls the loop.
  - `entry`: the facts and the condition's truth imply the arm's first facts.
  - `join`: an arm's last facts, with the condition snapshot's truth in that arm, imply
    the facts after the branch. A loop's facts after the loop are its invariant: they
    hold on entry and after the body.

  By induction over the statements (Hoare-style sequencing, the conditional rule and the
  invariant rule) the facts hold at every point of every execution from the empty
  facts at the start, so each rewritten statement computes what the original did. The
  premises of every query also include the fixed bytes (step 2, which stores never
  reach, so they hold everywhere) and each variable's value range from `ranges`, which
  each `step` obligation re-proves for the variable it assigns (with 0, the initial
  value, in every range).
- **Shared subexpressions** are forwarding: `set cse_N := e` assigns a fresh variable
  (its range that of `e`), the fact `e == cse_N` then stands as any other, and the `step`
  obligation of that assignment proves it.
- **Elimination** removes an assignment only where its variable is dead (backward
  liveness, with controls live at the end, and a proc's what is live after any call of
  it) and an `if` only where both arms are empty and
  its condition reads no volatile input; neither changes memory, controls or the writes.

`prove` recomputes the passes, checks that they reproduce the result, runs the
structural checks and discharges every obligation, reporting what stays open (a refuted
or unknown obligation, with its kind and program point, or those left when its time
budget ran out), the time and peak memory. A fact carried unchanged past a statement
that assigns none of its names and, if it reads memory, stores nothing, needs no query
(the frame rule); a query's premises are the facts its names reach and the known
conditions. Each query is small, so a whole call needs no more memory than its program.

Each query runs on a fresh solver through a simplifying tactic: a solver kept across
queries slows with every query it answers. The z3 term of a pure expression is built
once per memory and the values of the variables it reads, and the free symbols, ranges
and fixed bytes once per pass. Obligations are independent, so `--proof-jobs N` (or
`prove(jobs=N)`) discharges contiguous blocks of them in `N` worker processes, each with
its own z3 context; `tools/proofprofile.py` splits a proof's time between term
construction and `check`, and `tools/proofbench.py` times whole tunes.

`tools/spec_compare.py` plays tunes with two specs (and the tune's own 6502 with `--oracle`) call by call
and reports the first difference in writes, registers or memory, or with `--bench` the time per call.

## Complexity

`complexity.analyse(spec)` measures a spec as written, every build's branches included, to
triage what to simplify. A unit is a top-level object or proc, a machine's proc, handler or
object, a machine's declarations, or the schedule. Per unit:

- **nodes**: AST nodes; **decisions**: `if`/`elif` arms, `sif`, loops, `&&`/`||`, `ite`,
  object rows and each `if`/`when` of a row's assignments; **depth**: the deepest nesting
  of branches and loops.
- **clones**: subtrees that repeat with line numbers ignored (`--shape`: with state, signal
  and cell names ignored too), of at least `--min-nodes`. A group whose every occurrence sits
  in an occurrence of one other group of the same count is left out; one whose occurrences
  all sit in other groups kept is `nested`, and only the rest add to `clone_savings`, the
  nodes saved by stating each once: `(count - 1) * size`.
- **layout**: each `L.` field's uses as a condition (`guard`), elsewhere in code (`code`) and
  in declarations (`decl`), with the units using it.
- **coupling**: the units that write and that name each `state`, signal and cell.
- **addressing**: what a binding could hand over instead: relocation (`+` an `addr` field
  outside a cell's placement), split pointer tables, `word(...)` in code, and tables, views
  and object tables placed at a `u16` state.

- **chains** (`chains.find`): byte-wise arithmetic linked by `carry`/`borrow`. A carry is
  followed from the call that makes it through `let`s, proc parameters (`call`) and
  `state`/signals, where it leaves its unit (`escape`), to its uses: a lane (`u8(c)`,
  `u16(c)`, `ite(c, k, k')` in a sum), a carry-in, or a condition. Each chain's kind is
  `width` (its sum's carry lands in another variable: a low/high byte pair), `n-ary` (in
  the same one) or `flag`; its pairs list the low and high destinations with how often each
  is written. Per unit, a chain with one byte pair in one block is proved with z3 equal to
  one 16-bit add (`carry`) or subtract (`borrow`) of the base and operand pairs, with no
  carry in, a constant one or an input flag (`proved: hi:lo = bh:bl + oh:ol + c`), or
  `refuted`; reads of memory (`mem[...]`) and other syntax outside the straight-line subset
  are not tried. `saved` is the AST nodes of the chain's statements less those of the fused
  assignment. Escaping chains rank first: fusing cannot remove them.

`complexity.cover(spec, tunes, frames)` plays each tune its installed format binds to that
spec, with the spec substituted, on the Python backend. Under `complexity.probing()` every
statement first sets a probe control (`Lowerer.probe`), so after each frame the tool
reads which statements ran; a statement is named `origin:line:tag`, so statements of one kind
on one line count as one. `report` adds per unit the statements no tune ran, those at most
`--rare` tunes reached (with the tunes), and the frames run, plus each flag's tunes where it
is true, the flags constant over the tunes and how many flag combinations occur. Object rows
are counted in `decisions` but not probed. `delta(old, new)` lists the totals and unit
measures that differ between two reports (`--diff OLD.play`).

## Proof tooling

- **Transition relation (`smt.transition`).** The IR executes over z3: memory is
  an array of 8-bit values indexed by 16-bit addresses. Execution is guarded,
  so each store and assignment is an if-then-else on its path condition and one
  call is one term, with no path enumeration. Loops unroll to their bound.
- **Bounded checking (`smt.bmc`).** It checks invariants, asserts and loop bounds
  over N calls. Initial memory is either fully symbolic (constrained by
  `assume`) or concrete post-init memory with chosen bytes left symbolic
  (`smt.concrete_memory(data, symbolic=...)`). It returns the failing frame and
  property plus the cells' initial bytes from the counterexample.
- **Translation validation (`tv.validate`).**
  - **Inputs:** a spec routine (e.g. `voice[0].parse`) and the 6502 code at `pc`.
  - **The 6502 side** executes deity-informant-6502's p-code lift of the 6510 templates (the semantics jennings runs) over the same z3 memory. Paths fork on branches and merge at equal `(pc, call stack)`. JSR/RTS are tracked as calls.
  - **Constants:** lifted code bytes are constrained to the image. Bytes of the spec's `operand` cells stay symbolic and are read live from memory when the instruction executes.
  - **Stretches:** `stop=ADDR` (`tv ... --stop ADDR`) runs the code only to that address, for a spec routine that states the first part of a longer one; every path must reach it, and the comparison and `preserve` check happen there.
  - **The claim:** no byte either side wrote, outside the stack page and `scratch` cells, can differ afterwards; `preserve` registers survive; and the spec's own obligations hold.
  - **Assumption:** no data read aliases a return address the code itself pushed. The spec does not model the stack.
  - **Decimal flag:** clear on entry (ADC/SBC are binary) unless `registers` gives `D` or the spec reads `cpu.d`, which leaves it free. The lift's throw-away bus reads and read-modify-write dummy stores are not data accesses and are skipped.
  - **Refusal:** a constant store into lifted code is refused.
  - **Counterexample:** z3 rewrites reads through stores before solving. A counterexample carries the differing address and both bytes, the initial registers, every cell's initial bytes and the full 64 KiB model. `tv.replay` re-runs it concretely on jennings and the compiled spec to confirm it.

## Coverage matrix

Every mechanism the Music Assembler (pymusicassembler), defMON (pydefmon) and
GoatTracker 1/2 (pygoattracker) players use, and the construct that expresses it.
The tests exercise each construct with small generic specs on synthetic memory.

| Mechanism | Players | Construct |
|---|---|---|
| Play-call divider / tempo reload from an operand | MA | `clock` machine, `operand` cell, `row` signal |
| Per-row tick counter, tempo and funktempo table | GT2, GT1 | private tick/tempo cells, `ro` table, toggle |
| Multi-speed (several calls per frame) | GT2, defMON | schedule `for` over `L.calls`; host cadence (`playroutine_cadence`) per call |
| Every-NMI vs main-tick work | defMON | `clock` signal gating work in the schedule |
| Pattern row streams, packed rests, durations, command bytes | all | `stream` + `next`/`s[k]`, live memory, `grammar` view |
| Orderlists: repeat, transpose, loop/restart, jump, tempo commands | all | stream over the orderlist, bounded `while` for command chains |
| Arranger with counted/forever jumps, one shared loop counter | defMON | shared cells, guarded row cursor |
| ALT step end for all voices, acted on next tick | defMON | memory flag written by voices, read by an earlier machine next call; `latched` |
| Wavetable programs (delay, wave, command, jump; relative/absolute note) | GT2, GT1, MA | 1-based `ro` tables, pointer cells |
| Pulse tables / sweeps (12-bit, signed speed, clamp, direction flip) | GT2, GT1, defMON, MA | `u16` split cells, `sx`, `carry`/`borrow`, masks |
| Filter tables / cutoff sweeps shared per chip, run before channels | GT2, GT1, MA, defMON | machine ordered first in `schedule`, shared cells |
| sidTAB cascade with jump rows and bitmap-selected columns | defMON | per voice-layer instances, stream whose bitmap bytes select the following values |
| Arpeggio phase counters | GT1, MA | private counters, static `ite` |
| Portamento, toneporta (snap), vibrato ramp | GT2, GT1, MA | 16-bit cell arithmetic, compares |
| Detune without carry, slide accumulator | defMON | 8-bit add into the low byte only |
| Hard restart, gate timer look-ahead fetch, legato | GT2, GT1 | conditional SID stores from `operand` ADSR |
| Ghost registers (output one call late) | GT2 | cells written after the SID store |
| Gate on/off, trigger latch | all | memory-mapped `control` states (`in`/`goto`) |
| Transpose | all | cell arithmetic on note indices |
| Self-modified operands (immediates, abs,X bases) | MA, GT1, GT2 | `operand` cells; `mem[op + x]` |
| Self-modified opcode (ADC/SBC choice) | defMON | `operand` cell holding the opcode byte |
| Zero-page pointers and temporaries, `(zp),Y` | all | zero-page cells, `ind`, stream bases |
| Multiple SIDs / stereo voices | GT2, defMON | instances routed to SID bases by static index |
| Linked-list channel walk (variable count) | GT1 | runtime index into array cells, bounded `while` |
| Instruments, patterns and wave/pulse/filter rows as binder-laid lists, jagged by start index | rearranged song layouts | `ro` array states, `table`/`view`/`cursor` over them |
| Carry flag entering the play call | GT1 | `cpu.c` entry register |
| Several player instances in one image | MA, GT2 | `SpecPlayer` binding per trapped entry |
| Play wrappers / driver code calling the player | MA | `SpecPlayer` runs the 6502 play routine, trapping entries |
| `$01` banking (ROM-banked tables, banking by the play code) | MA | reads through the CPU's banked bus; stores to `$00`/`$01` reach the bus |
| Relocation (any base) | all | addresses bound from the layout |
| Uninitialised / power-on RAM, post-init state | all | spec runs on `EmuPlayer`'s post-init power-on RAM |
| SID register mirrors | MA | binding folds the mirror (layout) |

Not expressed, by design or not yet implemented:
- **Timing inside a call.** A call is an instant: a read of a `volatile` cell is
  an input whose value the spec does not tie to a cycle (see "Volatile inputs").
- **Timing of a trapped call under interrupts.** A tune with play address 0 runs
  on an `InterruptPlayer` (its interrupts live, `render_grid` framed at the play
  source's raises) and `SpecPlayer` traps each call into an `entries(view)` entry
  there and runs it as the spec. The call is an instant at the cycle the handler
  reaches it, so the cycles the 6502 would spend in it are not spent, and a
  handler that reaches an entry by a vector or `JMP` rather than `JSR` is
  returned from as an `RTS`. Pass `sid=` (the PSID/RSID) for the header's SID
  model and extra SIDs; without it a header is built around the image. A tune
  whose interrupts are taken 3 times (the raises `play_source` needs to name a
  play source) with no call reaching an entry plays only its own code, and
  `SpecPlayer` raises `SidParseError` (from `play_frame` or `render_grid`).
- **Opcodes.** Translation validation keeps opcodes constant: a routine that
  rewrites an opcode it then executes is refused, not modelled. The DSL still
  expresses such a choice as an `operand` cell.
