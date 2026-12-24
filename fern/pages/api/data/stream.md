---
title: "Checkpointable streams"
---

```lua
local source = sm.data.lines("records.txt")
local jsonl = sm.data.jsonl("records.jsonl")
local loader = sm.data.stream(source, { batch_size = 32 })
local records = loader()
sm.checkpoint.save("run.chk", { data = loader, model = model, optimizer = optimizer })
source:close()
jsonl:close()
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
