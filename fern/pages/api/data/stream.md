---
title: "Checkpointable streams"
---

```lua
local source = sm.data.lines("records.txt")
local jsonl = sm.data.jsonl("records.jsonl")
local csv = sm.data.csv("records.csv", { header = true })
local shard = sm.data.shard(jsonl, { index = 1, count = 2 })
local loader = sm.data.stream(source, { batch_size = 32 })
local records = loader()
sm.checkpoint.save("run.chk", { data = loader, model = model, optimizer = optimizer })
source:close()
jsonl:close()
csv:close()
shard:close()
```

## `sm.data.stream(source, options)`

Returns a callable loader with `next()`, `state_dict()`, and
`load_state_dict(state)`. It yields dense arrays of records by default
and returns `nil` at EOF.

- `batch_size` defaults to 1.
- `drop_last = true` discards a partial final batch.
- `collate(records)` can return one or more values, such as inputs and
  targets on CUDA. Its first result must be non-nil. Give the collation
  recipe a nonempty `collate_id` so restore can check for changes.

Custom sources implement `source:initial_cursor()`,
`source:read(cursor)`, and `source:fingerprint()`. Each read returns a
record and a cursor for the following record. A nil record signals EOF.
Cursors can contain strings, booleans, finite numbers, and plain tables.
Use `source:validate_cursor(cursor)` to reject invalid cursor values
before loading a checkpoint. The source fingerprint should identify the
data, ordering, and decoding recipe.

The loader commits after a complete batch has been read and collated.
On an error it retries from the same cursor. Implement readers so the
same cursor yields the same record. Save the loader after completing
the corresponding training update.

## `sm.data.lines(path, options)`

Creates a sequential source for a local file, with one string per line.
The last line may omit its newline. Restore validates the byte offset
and reads future records from that boundary. The source remains open
until `source:close()` or garbage collection.

Opening a file computes a content fingerprint in bounded memory. An
identical relocated file can resume. Pass `options.fingerprint` if you
already have a verified immutable content identity and want to skip
scanning the file. Keep the underlying file immutable while it is open.

## `sm.data.jsonl(path, options)`

Creates a checkpointable sequential source that decodes one strict RFC 8259
JSON value per line using the engine JSON parser. It composes with
`sm.data.stream`, including cursor validation, error rollback, and checkpoint
fingerprints. A line that is not valid JSON raises an error naming the record's
byte offset; a blank line is invalid.

- `max_depth` defaults to `64` and bounds nested arrays/objects.
- `fingerprint` passes an externally verified immutable content identity
  through to the underlying line source.
- The derived fingerprint includes the JSONL decoder version, `max_depth`, and
  the line-source fingerprint.

JSON `null` records decode to the core JSON parser's `null` sentinel table;
objects and arrays are plain Lua tables. Call `source:close()` when finished.
Closing is idempotent; later methods raise a closed-source error.

## `sm.data.csv(path, options)`

Creates a checkpointable sequential source decoding CSV records. Each record
is decoded to a dense array of strings using a strict single-line RFC 4180
subset; quoted fields support doubled quotes and embedded delimiters. Multiline
quoted fields and quotes inside unquoted fields raise errors naming the record's
byte offset.

- `delimiter` defaults to `","` and must be a single non-newline character.
- `quote` defaults to `"` and must differ from `delimiter`.
- `header = true` parses the first line as column names, skips it for records,
  exposes a copy through `source:header()`, and makes `initial_cursor()` point
  after it.
- `fingerprint` passes an externally verified immutable content identity
  through to the underlying line source.
- The derived fingerprint includes delimiter/quote byte codes, header mode, and
  the line-source fingerprint.

Cursors before the header and malformed records are rejected. `close()` is
idempotent; later operations raise a closed-source error. Sources compose with
`sm.data.stream`, including checkpoint restore, relocation, and fingerprint
validation.

## `sm.data.shard(source, options)`

Wraps any checkpointable source (`fingerprint()`, `initial_cursor()`, `read()`,
optional `validate_cursor()`/`close()`) and deterministically keeps every
`count`-th record starting at one-based `index`. Defaults are `index = 1` and
`count = 1`; `index` must be between 1 and `count`.

The wrapper cursor stores a version, the next global record position, and the
underlying source cursor. Validation delegates to the wrapped source;
`fingerprint()` includes the shard index/count and wrapped fingerprint, so
restoring a checkpoint in a different shard is rejected. `read()` skips
non-owned records using the wrapped source cursor; malformed wrapped records
still propagate. `close()` is idempotent and closes the wrapped source when it
provides `close()`.
