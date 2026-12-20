# Caching

Every download pysidtracker or a dependent suite makes lands under one cache
root, so one CI cache persists it all and nothing is fetched twice.

## Layout

The root is `$PYSID_TUNECACHE`, else `<root>/.tunecache` (`default_tune_cache`).
`default_cache(kind)` names each subdirectory:

| path | contents | written by |
|---|---|---|
| `.tunecache/<HVSC relpath>` | HVSC `.sid` tunes | `fetch_tune`, `resolve_tune`, the `hvsc` fixture, `pysid-tune-fetch` |
| `.tunecache/DOCUMENTS/Songlengths.md5` | HVSC song lengths | `song_frames` |
| `.tunecache/native/` | CSDB release files + `SHA256SUMS.txt` | `fetch_csdb`, `pysid-fixtures fetch`, the `native` fixture |
| `.tunecache/archives/` | SHA-256-pinned downloads and archive members | `fetch_verified`, `fetch_archive_member` |
| `.tunecache/disks/` | `.d64` images | `fetch_disk`, `fetch_prgs`, the `disk_prgs` fixture |
| `.tunecache/roms/` | C64 ROMs | `roms`, the `c64_roms` fixture |
| `.tunecache/csv/` | sidtrace oracle traces | `oracle_grid`, `assert_oracle_match`, `make_oracle_fixtures`, the `sidtrace_oracle` fixture |

Every fetch defaults its `cache_dir` to its row; pass one only to isolate a
test. `$HVSC` (a local HVSC tree) and `$C64_ROMS` are read-only sources checked
before the cache, not cache locations.

## Downloads

HTTP downloads use pyfixturecache. Transient failures and empty
`200` bodies retry with backoff, and requests to a `HOST_INTERVAL` host (CSDB)
are serialised across processes sharing a user and temporary directory, spaced by its interval, so parallel test workers
never trip CSDB's throttling. Pinned objects use per-digest locks in the shared store and `fetch_csdb` holds the native cache's lock.

## Local priming

Pinned downloads, archive members and native manifests use pyfixturecache.
Set these variables before running the usual fixture commands or tests.

```sh
export FIXTURECACHE_DIR="$PWD/.tunecache/objects"
export FIXTURECACHE_SOURCES=/local/upstream:/local/backup
export FIXTURECACHE_OFFLINE=1
pysid-fixtures fetch tests/fixtures/native.txt
```

The source trees may contain renamed files, an unpacked archive member or a
pinned archive. Files are matched by SHA-256. Without `FIXTURECACHE_DIR`,
each archive or native cache has a private `.fixturecache` subdirectory.
Named copies remain available to callers. A valid legacy archive can supply
new members offline. Use `$HVSC` and `$C64_ROMS` for unpinned domain sources.
The offline switch covers the shared fixture HTTP transport, not external tools.

## CI

The `anarkiwi/pysidtracker/.github/actions/cache` composite action restores and
saves `.tunecache` (oracle traces apart, keyed on the sidtrace image digest) and
optionally pre-fetches before the suite:

```yaml
- run: pip install -e ".[dev]"
- uses: anarkiwi/pysidtracker/.github/actions/cache@v0.30.0
  with:
    key: ${{ hashFiles('tests/fixtures/*.txt', 'tests/test_oracle_hvsc.py') }}
    sidtrace: "true"                     # oracle jobs only
    tunes: tests                         # pysid-tune-fetch --tests tests
    native: tests/fixtures/native.txt    # pysid-fixtures fetch <manifest>
- run: pytest -n auto
```

`key` hashes the files that name what the suite fetches; a change restores the
previous cache and saves a superset. Pin the action to a pysidtracker release
tag, which dependabot's `github-actions` ecosystem keeps current.
