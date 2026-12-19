# Play cadence

`playroutine_cadence(data, *, clock=None, frames=8, subtune=0, max_cycles=8_000_000)`
returns a `Cadence`: how often the play routine is called, derived from how the
tune's interrupts are actually programmed. The SID header's speed bit is never
read as the answer. It only selects what sidplayfp's PSID driver arms before
init, and anything init or play programs afterwards overrides it. The header
clock bits only pick PAL or NTSC (unless `clock` is given).

## What sidplayfp's PSID driver does

libsidplayfp (`src/psiddrv.a65`, `src/psiddrv.cpp`) relocates a small driver
into the first free page from `$04` up that is outside the tune and
`$A0`–`$BF`. Before the tune is placed it clears `$0000`–`$03FF`, stores the
PAL/NTSC flag at `$02A6` (1 for PAL) and the vectors below. On reset the CPU
jumps straight to the driver, so the KERNAL
initialisation never runs and every CIA register keeps its reset value
(timers stopped, latches `$FFFF`, all interrupts masked). The driver then:

1. masks the VIC IRQ (`$D01A=0`), acknowledges `$D019`, writes `$7F` to both
   CIA ICRs and reads them;
2. sets `$D418=$0F`;
3. loads CIA #1 Timer A's latch with the KERNAL 60 Hz value (`$4025` PAL,
   `$4295` NTSC);
4. sets the raster compare to line 311 for an RSID whose clock matches the
   machine, else line 0;
5. for a PSID with a play address, points `$0314` at its `irqjob`;
6. arms one interrupt source. A PSID song whose speed bit is 0 gets the raster
   IRQ (`$D01A=$81`). An RSID (speed always treated as CIA), or a PSID song
   whose bit is 1, gets CIA #1 Timer A in continuous mode with its IRQ enabled
   (`$DC0D=$81`, `$DC0E=$01`);
7. sets `$01` (`$37`, or the bank holding init for a PSID) and calls init with
   the subtune in A. The I flag is set for a PSID and clear for an RSID;
8. for a PSID, sets `$01=$37` when there is a play address, clears I and idles.
   An RSID's driver just idles.

`irqjob` saves `$01`, calls play, acknowledges the VIC (`DEC $D019`) and, as
`irqret`, reads `$DC0D` and returns. An RSID's `$0314` points at `irqret`, so
an interrupt the tune does not claim plays nothing. The vectors `$0316`/`$0318`
hold the driver's halt for a PSID and the KERNAL defaults for an RSID.

## Model

`playroutine_cadence` writes that driver state through the same register
semantics the tune's own writes go through, and installs the driver's `irqjob`,
`irqret` and idle loop as 6502 code in the driver's page. It then runs init on
jennings and raises and takes interrupts as the C64 does:

- **VIC raster:** a raise at the compare line each frame. The line is asserted
  until it is acknowledged by a write of bit 0 to `$D019` (read-modify-write
  instructions included). `$D019` reads give the flag and the IRQ bit.
- **CIA timers:** each CIA's Timer A and B latches, control registers
  (start, one-shot, force load, Timer B counting Timer A) and ICR mask. A
  running timer underflows every `latch + 1` cycles and stops after one
  underflow in one-shot mode. The ICR flags assert the IRQ (CIA #1) or NMI
  (CIA #2) while unmasked and unread. Reads of the timer counters, the
  control registers and the ICR give the modelled values.
- **Dispatch:** an IRQ is taken when the line is asserted and I is clear. An
  NMI is taken on each new edge. With the KERNAL banked in (`$01` bit 1) the
  CPU goes through `$0314` (after the KERNAL's `A`/`X`/`Y` push) or `$0318`,
  else through `$FFFE`/`$FFFA` in RAM. Code that leaves a handler into KERNAL
  ROM gets what sidplayfp's ROM-less KERNAL (`SystemROMBanks.h`, NOPs sliding
  into a few stubs) does: up to `$EA7E` (e.g. `JMP $EA31`) it reads `$DC0D`,
  acknowledging CIA #1, then pulls the registers and returns; `$FE47` just
  returns; elsewhere (e.g. `JMP $EA81`, `JMP $FEBC`) it pulls and returns.

Every SID write is attributed to the innermost running interrupt handler: each
taken interrupt pushes the raise it serves (an NMI's own, or for an IRQ the
earliest raise still asserting the line), each `RTI` pops, and a `BRK` pushes
the running one. Writes outside every handler (init, a main loop) belong to no
source. This is how the sidtrace oracle's entry and `rti` rows are read (see
`docs/oracle-testing.md`). The play source is the one whose raises drive the most
distinct SID registers, then the one with the most writing raises, so a
sample player that drives only `$D418` at audio rate does not outvote the
music routine. A source must raise at least twice in the measured window.
Init is run until it returns or idles (a `JMP *`), then `frames` more video
frames. If it never does, the run stops at `max_cycles`. The last `frames - 1`
frames are measured:

- a raster source gives `calls_per_frame` (its raises per frame) and
  `raster_lines` (the compare lines that fired). A play routine chaining `$D012`
  through k lines is k calls per frame, however unevenly they are spaced;
- a continuous timer gives `cycles_per_call = latch + 1`; a one-shot timer that
  play restarts gives the mean raise interval. `dynamic` is set when the
  period changed while it was measured;
- if no interrupt was followed by SID writes, `source` is `None` and
  `cycles_per_call` is one video frame.

`TriggerSource` is `PAL_VIDEO`, `NTSC_VIDEO`, `CIA_TIMER` (CIA #1) or
`NMI_TIMER` (CIA #2). `Cadence.calls_per_second` is
`calls_per_frame * clock_hz / frame_cycles`.

## Validation against sidplayfp

`python -m pysidtracker.cadence_check` compares any `module:function` cadence
(default `pysidtracker.cadence:playroutine_cadence`) with the sidtrace oracle's
interrupt rows for subtune 1 of every distinct tune in one or more survey
`tunes.csv` files:

```bash
python -m pysidtracker.cadence_check run $HVSC */.hvsc-survey/tunes.csv --work .cadence-check --jobs 24
python -m pysidtracker.cadence_check report .cadence-check/cadence.csv
```

The measured source is picked from the trace's SID writes by the same rule
(`play_source`: each write attributed to the innermost running handler; among
sources raised at least three times, most distinct registers, then most writes). A
trace with no `rti` rows (a handler that never returned) has no known source, so its
`meas_source` is empty and its rate is unmeasured, grading `no_raises`. Its rate is
otherwise taken over its raises after the first, which init can hold back. A row
agrees when the source matches and the predicted calls over the measured span are
within one frame's calls of the count. Verdicts: `agree`, `rate`, `source`, `unknown`
(no predicted source), `no_raises`, `oracle_error`, `cadence_error`.

## Measured cadence from the interrupt host

`playroutine_cadence` models interrupts without the cycles the VIC steals or the
CIA pipeline, and measures a few frames, so a tempo that varies or a source that
needs cycle-exact timing can come out wrong. `irqhost.host_cadence(data, *,
clock=None, subtune=0, seconds=10.0)` instead runs the tune on the
[interrupt host](irqhost.md), whose trace is the oracle's, and measures it the way
`cadence_check` measures the oracle: the play source by `play_source` (raised at
least three times), its rate over the raises after the first. It returns a
`Cadence` (`latch` is `None`; `dynamic` when a timer source's gaps vary) at the
cost of emulating `seconds` of the tune.

```bash
python -m pysidtracker.cadence_check run $HVSC tunes.csv --work .cadence-check \
    --cadence pysidtracker.irqhost:host_cadence --jobs 6
```

## Play calls in a documented length

`pysidtracker.songlength` turns HVSC's `DOCUMENTS/Songlengths.md5` into play
calls:

- `read_songlengths(path)` maps the lower-case hex MD5 of the whole `.sid`
  file (the `.md5` database's key; the retired `Songlengths.txt` hashed only
  parts of the file) to the seconds of each song, `m:ss[.fff]`.
- `calls_per_second(tune, song)` is `playroutine_cadence(...).calls_per_second`
  for 1-based `song`. From the header it takes only the clock bits and the
  song's speed bit (RSID: always CIA), as the driver above arms them; the rate
  itself comes from running init and play on jennings, so raster chains, CIA
  latches set by init (multispeed included) and NMI timers all count. A PAL
  raster song plays one call per PAL frame, about 50.12 a second rather than 50.
- `song_calls(tune, song, lengths)` is `ceil(seconds * calls_per_second)`, or
  `None` when `lengths` lacks the file's MD5 or that song; a `song` outside the
  header's songs raises `ValueError`. `song_calls_all(tune, lengths)` is
  `{song: calls}` for every listed song, or `None` when the MD5 is unlisted.
