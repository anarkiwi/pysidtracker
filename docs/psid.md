# PSID under sidplayfp's driver

`pysidtracker.psid` gives a PSID tune as jennings' proofs and vagrant-moses' lift host see
it: play's state and machine under `irqhost`'s build of sidplayfp's driver, and the RAM and
driver tail a machine boots a tune with. The devices need vagrant-moses' native core.

## State and machine for proofs

`flow_survey --states pysidtracker.psid:psid_states --machine pysidtracker.psid:psid_machine`
proves a PSID's first song. Both run that song under the driver to play's second entry and
share that run.

- `psid_states(psid)` gives a `NativeMPU` with the RAM and registers at play's first entry (the
  stack pointer keeps play's frame clear of the driver's).
- `psid_machine(psid, play, max_cycles=MAX_CYCLES)` gives the device of that run
  (vagrant-moses `Machine.device`), whose `next_entry` schedules every call and whose
  `entry_regs` gives each call's registers.
- `psid_play_p(psid, song)` gives the P the driver enters play with, a lift's `CGEN_PLAY_P`.
- `reference(image, song, calls, budget)` is the Python machine's run under the driver, with
  every I/O access; `driven(image, song, run)` is the native device at its first entry.
- `driver_span(image)` is where `irqhost` places the driver: the start of the page sidplayfp
  reserves for it (the PSID v2 header's relocation page, else the first page clear of the
  tune and BASIC ROM), which the tune is not to use. `driver_free(image)` is the rest of that
  page, written by neither the driver nor the tune: room for an entry stub.
- `psid_entry_regs(psid, song, calls=3000)` gives the A, X, Y and P the driver enters play
  with, checked equal at each of the first `calls` entries (a `ValueError` names the values
  where they vary); `entry_run` is that run. An entry is a fetch at play reached by the
  driver's `JSR play` (`driver_call`); the tune's own calls or jumps to play are not entries.
  The run ends where `CALL_CYCLES` pass without one.
  `tools/entry_regs_survey.py` checks it over a list of PSIDs' first songs. It refuses a song
  whose driver entries differ (a play that lets the driver's IRQ in while it runs) and one
  whose driver stops calling play (a play that never returns).
- `psid_init_regs(psid, song)` gives the A, X, Y and P the driver enters init with.

## Boot RAM

The RAM libsidplayfp's driver (`psiddrv.a65`, `SidTuneBase::placeSidTuneInC64mem`) leaves for
a tune's init, without its cycle timing or I/O. `vagrant_moses.c64.psid_iomap(addr)` gives the
`$01` the driver banks in for PSID code at `addr`.

- `psid_boot_image(kind, load, end, init, ntsc=False, image=None, sentinel=None) ->
  bytearray`: `kind` is `"PSID"`, `"RSID"` or `"BASIC"` (an RSID with the C64 BASIC flag);
  the tune's bytes are `image[load:end]` (`image` a 64 KiB RAM, default vagrant-moses'
  `poweron_ram()`). In order: the driver clear (`poweron.PSID_DRIVER_CLEARED`); for an RSID
  the booted-KERNAL RAM (vagrant-moses `roms.poweron_writes`, `RomFetchError` offline); the
  PAL/NTSC flag; CINV `$EA7E` (RSID) or CINV/CBINV/NMINV `$EA7E`/`$FCE2`/`$FCE2` (PSID), none
  for BASIC; the tune placement (`poweron.place_tune`); then, given a `sentinel`, the driver
  tail.
- `psid_driver_tail(kind, init, sentinel) -> (code, returns)`: code ending at a host's return
  trap `sentinel` standing in for the driver's, cycle for cycle. A PSID enters at its start
  (`sei`/`jmp init`), and `returns` is where init's RTS lands.

The song number and the CIA/raster speed choice reach only init's accumulator, the BASIC
subtune hook in ROM and the driver's I/O timing, not RAM. Outside its own driver's page and
the vectors pointing into it, the image is the RAM `irqhost` boots a tune on
(`tests/test_psid_boot.py`).

## Slot table entries

`pysidtracker.slots` reads the run of `JMP abs` slots many players start with at their load
address (init, play, stop, sound effects, volume) as dejennings entries of kind `slot`. It
imports only numpy and vagrant-moses, and the package imports its other modules on first use.

- `slot_entries(mem, load, loaded=None, most=16) -> {address: "slot"}`: the run at `load` of
  the 64 KiB `mem`, ascending. It ends at a byte that is not `JMP`, a slot not wholly loaded
  (`loaded`, bool [65536], default all) or past `$FFFF`, a slot whose target is not loaded,
  or after `most` slots.
- `add_slots(img, most=None, port=None) -> img`: adds them to a dejennings `Image` at
  `img.header["load"]`. A new slot's `$01` is `port`, else `$37` for an RSID (`img.kind ==
  "rsid"`), else `psid_iomap`'s; an entry the image already holds (init, play) keeps its kind
  and port.
