---
title: "Checkpointable streams"
---

```lua
local source = sm.data.lines("records.txt")
local combined = sm.data.chain(source, source)
local combined_alias = sm.data.concat(source, source)
local paired = sm.data.zip(source, sm.data.range(1, 100))
local round_robin = sm.data.interleave(source, sm.data.range(1, 100))
local repeated_each = sm.data.repeat_each(source, { times = 2 })
local windowed = sm.data.window(source, { size = 3, stride = 1 })
local expanded = sm.data.flat_map(source, { map_id = "expand-v1", map = function(record) return { record } end })
local numbered = sm.data.enumerate(source)
local json_array = sm.data.json("records.json")
local jsonl = sm.data.jsonl("records.jsonl")
local csv = sm.data.csv("records.csv", { header = true })
local shard = sm.data.shard(jsonl, { index = 1, count = 2 })
local shuffled = sm.data.shuffle(source, { capacity = 8, seed = 42 })
local sliced = sm.data.slice(source, { offset = 2, limit = 5 })
local tokenizer = sm.tokenizer.from_pretrained("tokenizer-dir")
local tokenized = sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 128 })
local mapped = sm.data.map(source, { map_id = "decode-v1", map = function(record) return record end })
local filtered = sm.data.filter(source, { filter_id = "nonempty-v1", predicate = function(record) return record ~= "" end })
local array_source = sm.data.array({ "a", "b", "c" }, { fingerprint = "fixture-v1" })
local numbers = sm.data.range(1, 10, 2)
local tabular = sm.data.tsv("records.tsv", { header = true })
local cycled = sm.data.cycle(source, { times = 2 })
local taken = sm.data.take(source, 100)
local selected = sm.data.select(source, { indices = { 1, 3, 5 } })
local lines_written = sm.data.lines_write("records.txt", { "a", "b" })
local json_written = sm.data.json_write("records.json", { id = 1 })
local jsonl_written = sm.data.jsonl_write("records.jsonl", { { id = 1 } })
local csv_written = sm.data.csv_write("records.csv", { { "a", 1 } }, { header = { "name", "count" } })
local tsv_written = sm.data.tsv_write("records.tsv", { { "a", 1 } }, { header = { "name", "count" } })
local raw_written = sm.data.bytes_write("tokens.bin", "raw bytes")
local raw_source = sm.data.bytes("tokens.bin", { chunk_size = 4096 })
local limited = sm.data.limit(source, 100)
local skipped = sm.data.skip(source, 10)
local filtered_mapped = sm.data.filter_map(source, {
    filter_id = "nonempty-v1", predicate = function(record) return record ~= "" end,
    map_id = "decode-v1", map = function(record) return record end,
})
local padded = sm.data.pad_sequence({ sm.tensor({ 1, 2 }), sm.tensor({ 3 }) }, { padding_value = 0 })
local packed, packed_document_ids = sm.data.pack_sequences({ sm.tensor({ 1, 2 }), sm.tensor({ 3, 4 }) }, {
    length = 3, separator = 0, padding_value = 0, return_document_ids = true,
})
local document_mask = sm.data.document_mask(packed_document_ids)
local loader = sm.data.stream(source, { batch_size = 32 })
local records = loader()
sm.checkpoint.save("run.chk", { data = loader, model = model, optimizer = optimizer })
source:close()
jsonl:close()
csv:close()
shard:close()
```

## `sm.data.stream(source, options)`

Returns a callable loader with `next()`, `state_dict()`,
`load_state_dict(state)`, and `reset()`. It yields dense arrays of records by
default and returns `nil` at EOF. `reset()` rewinds to the source's initial
cursor and clears exhausted state; it does not re-read the source until the next
`next()` call.

- `batch_size` defaults to 1.
- `drop_last = true` discards a partial final batch.
- `collate(records)` can return one or more values, such as inputs and
  targets on CUDA. Its first result must be non-nil. Give the collation
  recipe a nonempty `collate_id` so restore can check for changes.
- `map(record)` transforms each non-EOF record before collation; give it a
  nonempty `map_id`. The transform must be pure and return a non-nil item.
  Mapping errors roll back the batch, and the derived fingerprint includes
  the mapping ID so restore rejects changed transforms.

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

## `sm.data.bytes(path, options)`

Creates a sequential source of fixed-size raw byte-string chunks from a local
binary file. `options.chunk_size` defaults to `4096` and must be a positive
exact integer; the final chunk may be shorter. Set `drop_last = true` to omit
the final short chunk from iteration. Options also accept nonempty `fingerprint`
to replace content hashing with an external version token. The source identity
is `bytes-v1:chunk_size=<n>:...`. Cursors are byte offsets at
chunk boundaries (or EOF); `validate_cursor` rejects non-boundary offsets.
`read(offset)` returns `chunk, next_offset`, detecting truncated or changed
files, and `close()` releases the file handle and is idempotent. Files beginning
with the gzip magic are decompressed transparently through system zlib with
the `bytes-gzip-v1:` identity prefix, decompressed cursors/chunks, and raw
compressed-byte hashing; `drop_last` and external `fingerprint` semantics match
plain byte sources.

## `sm.data.bytes_write(path, data, options)`

Atomically writes a Lua string to a binary file and returns the resolved
destination path. `options.overwrite` (default `false`) replaces an existing
file; `options.append = true` concatenates the bytes to existing contents and
cannot be combined with `overwrite`. Empty appends leave existing bytes
unchanged. Validation happens before publication; unknown options and
non-string data raise errors.

## `sm.data.lines(path, options)`

Creates a sequential source for a local file, with one string per line.
The last line may omit its newline. Restore validates the byte offset
and reads future records from that boundary. The source remains open
until `source:close()` or garbage collection.

Files whose first two bytes are the gzip magic are decompressed
transparently through system zlib (`libz`), with cursors and
`max_line_bytes`/`skip_blank`/`strip_cr`/`comment` semantics measured over
the uncompressed byte stream. Gzip fingerprints use the `lines-gzip-v1:`
prefix, record the uncompressed size, and hash the raw compressed file
bytes in bounded memory; plain line sources never load zlib. JSONL and CSV
sources inherit this gzip support through their line source.

Opening a file computes a content fingerprint in bounded memory. An
identical relocated file can resume. Pass `options.fingerprint` if you
already have a verified immutable content identity and want to skip
scanning the file. Keep the underlying file immutable while it is open.
Pass `skip_blank = true` to skip empty lines, `max_line_bytes` to reject
overlong physical lines, and `strip_cr = true` to remove trailing `\r`
characters (fingerprint settings). JSONL sources forward `skip_blank`,
`max_line_bytes`, `strip_cr`, and `skip_rows`; CSV sources support `skip_blank`,
`max_line_bytes`, and `skip_rows`; multiline quoted CSV fields preserve their
embedded blank lines.

## Gzip output

`json_write`, `jsonl_write`, `lines_write`, `bytes_write`, `csv_write`, and
`tsv_write` accept `gzip = true` to write atomic gzip-compressed output via
system zlib (optional `compression_level` 0–9 requires `gzip = true`); gzip output cannot be appended and still enforces overwrite
protection. All corresponding readers auto-detect the gzip magic bytes.

## `sm.data.jsonl(path, options)`

Creates a checkpointable sequential source that decodes one strict RFC 8259
JSON value per line using the engine JSON parser. It composes with
`sm.data.stream`, including cursor validation, error rollback, and checkpoint
fingerprints. A line that is not valid JSON raises an error naming the record's
byte offset; a blank line is invalid.

- `max_depth` defaults to `64` and bounds nested arrays/objects.
- `fingerprint` passes an externally verified immutable content identity
  through to the underlying line source.
- `strip_cr = true` removes trailing carriage returns before decoding.
- `fields` selects and reorders keys from JSON object records. Entries are
  non-empty strings; dot-separated paths select nested object fields (for
  example `"user.name"`), and projected records preserve nested objects.
  The option must be a non-empty dense array of unique non-empty paths with no
  prefix conflicts (for example `"a"` and `"a.b"`). Every selected path must
  exist; null/array/non-object records and non-object intermediate values raise
  explicit errors naming the byte offset and projected path. Null leaf values
  are preserved.
- `skip_rows` is a non-negative exact integer (default `0`) that skips complete
  JSONL records before decoding begins. Cursors before the skipped boundary are
  rejected, and requesting more skipped records than the source contains raises
  `JSONL skip_rows exceeds available records`.
- The derived fingerprint includes the JSONL decoder version, `max_depth`,
  `skip_rows`, `strip_cr`, and the line-source fingerprint.

JSON `null` records decode to the core JSON parser's `null` sentinel table;
objects and arrays are plain Lua tables. Call `source:close()` when finished.
Closing is idempotent; later methods raise a closed-source error.

## `sm.data.csv(path, options)`

Creates a checkpointable sequential source decoding CSV records. Each record
is decoded to a dense array of strings using a strict RFC 4180 subset; quoted
fields support doubled quotes, embedded delimiters, and embedded newlines.
Quotes inside unquoted fields and unterminated quoted fields raise errors naming
the record's byte offset.

- `delimiter` defaults to `","` and must be a single non-newline character.
- `quote` defaults to `"` and must differ from `delimiter`.
- `header = true` parses the first record as column names, skips it for records,
  exposes a copy through `source:header()`, and makes `initial_cursor()` point
  after it.
- `skip_rows` is a non-negative exact integer (default `0`) that skips complete
  decoded records before the header or first data record; skipping respects
  quoted newlines and the blank/comment settings, and requesting more records
  than the source contains raises an error.
- `columns` requires `header = true` and selects/reorders records using a
  non-empty dense array of unique non-empty column names. `header()` returns the
  projected header, missing/ambiguous columns and short records raise explicit
  errors, and the derived fingerprint includes the selected column list.
- `types` requires `header = true` and is a non-empty table mapping column names
  to `"string"`, `"int32"`, `"int64"`, `"float32"`, `"float64"`, or `"bool"`.
  Values convert per row: integers require decimal digits within the exact Lua
  integer range (int32 additionally enforces its 32-bit range), floats require
  finite numeric text (float32 rounds through single precision), and booleans
  accept case-insensitive `true`/`false`/`1`/`0`. Invalid values raise errors
  naming the column type and record byte offset; untyped columns remain
  strings. Type mappings are validated against header names and included in the
  fingerprint.
- `fingerprint` passes an externally verified immutable content identity
  through to the underlying line source.
- The derived fingerprint includes `skip_rows`, selected columns, type
  mappings, delimiter/quote byte codes, header mode, and the line-source
  fingerprint.
- `max_columns` optionally caps the number of parsed fields per record;
  `skip_blank`, `max_line_bytes`, `comment`, and `trim_whitespace = true`
  (trims spaces/tabs around unquoted fields, preserving quoted fields) are also
  supported.

Cursors before the header and malformed records are rejected. `close()` is
idempotent; later operations raise a closed-source error. Sources compose with
`sm.data.stream`, including checkpoint restore, relocation, and fingerprint
validation.

## `sm.data.lines_write(path, records, options)`

Atomically writes a dense array of strings as newline-terminated lines.
`options` accepts boolean `overwrite` (default `false`; existing files raise)
and boolean `append` (default `false`). `overwrite` and `append` cannot be
combined. Records must be strings without `\n` or `\r`; empty strings write
blank lines. With `append = true`, existing bytes are preserved and atomically
rewritten with the new lines; if the existing file is nonempty and lacks a
trailing newline, a separator newline is inserted before new records. Empty
record arrays leave an existing file unchanged and create an empty file when
absent. Returns the resolved destination path.

## `sm.data.json_write(path, value, options)`

Atomically writes one JSON value plus a trailing newline to `path`. `options`
accepts boolean `overwrite` (default `false`; existing files raise), positive
exact-integer `max_depth`, and optional non-negative exact-integer `indent`
(pretty-printed JSON with a trailing newline). Values follow `sm.json.encode` strictness (finite
numbers, valid UTF-8 strings, plain tables or `json.array`/`json.object`), and
encoding happens before publication so failures leave existing files untouched.
Returns the resolved destination path.

## `sm.data.jsonl_write(path, records, options)`

Atomically writes a dense array of JSON records, one compact JSON value per
line. `options` accepts `overwrite`, `append`, and `max_depth`; records are
validated as a dense array and encoded before atomic publication. With
`append = true`, existing bytes are preserved, a missing trailing newline is
inserted before new records when needed, and an empty record array leaves the
file unchanged (creating an empty file when absent). `overwrite` and `append`
cannot be combined. Returns the resolved destination path.

## `sm.data.csv_write(path, records, options)`

Atomically writes dense rows to CSV. `options` accepts `overwrite`, `append`,
single-character `delimiter` (default `,`) and `quote` (default `"`, must differ
from delimiter), and optional dense `header`. Cells may be strings, finite
numbers (formatted with `%.17g`), or booleans (`true`/`false`); fields
containing the delimiter, quote, newline, or leading/trailing whitespace are
quoted and embedded quotes doubled. Rows and headers must be nonempty dense
arrays. With `append = true`, existing bytes are preserved and rows are
appended atomically; a nonempty existing file without a trailing newline gets
a separator newline, and supplying `header` when appending to a nonempty file
raises an error. `overwrite` and `append` cannot be combined. Returns the
resolved destination path.

## `sm.data.tsv_write(path, records, options)`

Same atomic row writer as `csv_write` with a tab delimiter fixed and
`options.delimiter` rejected; `overwrite`, `append`, `quote`, and `header` are
accepted with the same append rules.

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

## `sm.data.tokenized(source, options)`

Wraps a checkpointable source whose records are strings and yields 1D token-ID
tensors from `tokenizer:encode(record)`.

- `tokenizer` must implement `encode(text)` returning an integer array and
  `state_dict()` returning a plain table.
- `add_special_tokens` defaults to `true` and controls whether
  `tokenizer:encode(record, { add_special_tokens = ... })` inserts configured
  special tokens; setting it to `false` is recorded in the derived fingerprint.
- `max_length` optionally truncates longer token sequences and must be a
  positive exact integer; truncation is applied after special tokens.
- `dtype` defaults to `"int64"` and may be `"int32"` or `"int64"`.
- `bos_id`/`eos_id` optionally prepend/append non-negative exact integer token
  IDs; they participate in the fingerprint.
- `skip_long = true` (requires `max_length`) skips entire source records whose
  token count after special-token insertion exceeds `max_length`.
- `skip_empty = true` skips records whose token count (after special-token
  insertion) is zero.
- `truncation_side = "left"` keeps the final `max_length` tokens (default
  `"right"` keeps the prefix).
- Cursor state delegates to the wrapped source cursor; the derived fingerprint
  includes the tokenizer state digest, dtype, max length, and wrapped source
  fingerprint so checkpoints reject changed tokenizers or settings.
- `close()` is idempotent and closes the wrapped source when it provides
  `close()`.

## `sm.data.map(source, options)`

Wraps any checkpointable record source with a pure per-record transform.

- `map(record)` must return a non-nil mapped record; `map_id` must be a
  nonempty string identifying the transform recipe.
- Transform errors propagate and preserve stream rollback semantics; cursor
  delegates to the wrapped source and the derived fingerprint includes
  `map_id` plus the wrapped source fingerprint.
- `close()` is idempotent and closes the wrapped source when it provides
  `close()`.

## `sm.data.range(first, stop, step)`

Creates a sequential numeric range source with exclusive `stop` and optional
nonzero `step` (default `1`). Cursor is the integer element offset; validation
rejects out-of-range or non-integer cursors. The fingerprint records
`first`/`stop`/`step`/`count`; `close()` is idempotent.

## `sm.data.filter(source, options)`

Wraps a checkpointable record source and emits only records for which
`predicate(record)` returns `true`.

- `predicate` must return a boolean and `filter_id` must be a nonempty string.
- Cursor delegates to the wrapped source; predicate errors/validation preserve
  stream rollback, and the derived fingerprint includes `filter_id` and the
  wrapped source fingerprint.
- `close()` is idempotent and delegates when available.

## `sm.data.array(values, options)`

Copies a dense in-memory Lua array into a checkpointable sequential source.

- `options.fingerprint` identifies the immutable array content; when omitted,
  a deterministic digest is derived for plain string/number/boolean/table data
  (pass an explicit fingerprint for arbitrary values).
- Cursor is the integer offset into the copied array; validation rejects
  out-of-range or non-integer offsets. `close()` is idempotent.

## `sm.data.slice(source, options)`

Wraps any checkpointable record source with offset/limit slicing.

- `offset` defaults to `0` and skips that many leading records.
- `limit` defaults to `nil` (all remaining records) and must be a non-negative
  exact integer when provided.
- Cursor state stores the wrapped source cursor, skipped count, and emitted
  count; validation rejects inconsistent state, and the derived fingerprint
  includes `offset`, `limit`, and the wrapped source fingerprint.
- `close()` is idempotent and closes the wrapped source when it provides
  `close()`.

## `sm.data.shuffle(source, options)`

Wraps any checkpointable record source in a bounded deterministic shuffle
buffer and exposes the same source interface (`fingerprint()`,
`initial_cursor()`, `read()`, `validate_cursor()`, and `close()`).

- `capacity` defaults to `1024` and must be a positive integer; `capacity = 1`
  preserves source order.
- `seed` defaults to `1` and must be an integer in `[1, 2147483646]`.
- Each cursor stores the pending buffered records, wrapped source cursor,
  exhausted flag, and PRNG state so saved streams resume exact output ordering.
  Buffered records and cursors must be plain checkpoint data (finite numbers,
  strings, booleans, or plain tables).
- The fingerprint includes `capacity`, `seed`, and the wrapped source
  fingerprint, so restore rejects changed shuffle settings or sources.
- `close()` is idempotent and closes the wrapped source when it provides
  `close()`.

## `sm.data.pad_sequence(sequences, options)`

Pads a nonempty dense array of tensors along a variable batch/first dimension
and stacks them into a batch-first tensor. Sequence tensors must share rank,
dtype, device, and trailing dimensions; rank-one sequences are accepted, and
empty leading lengths are preserved. `padding_value` defaults to `0` and must
be a valid scalar for the sequence dtype. Padding is performed under no-grad
and returns a new detached tensor; the input values and gradients are not
modified. `padding_side` may be `"left"` or `"right"` (default right), and
`pad_to_multiple_of` rounds the padded length up to a positive multiple.
`max_length` caps the padded length and truncates longer sequences on the side
selected by `truncation_side` (`"right"` default keeps the prefix, `"left"`
keeps the suffix); lengths/masks reflect truncated lengths and
`pad_to_multiple_of` applies after truncation. `return_lengths = true`
additionally returns an int64 `{count}` length tensor, and `return_mask = true`
returns a bool `{count, max_length}` valid-token mask (true for real tokens).
With both enabled the return order is output, lengths, mask.

## `sm.data.pack_sequences(sequences, options)`

Packs a dense array of 1D same-dtype/device tensors into a flat token stream and
splits it into batch-first rows of fixed `length`. A scalar `separator` is
inserted between nonempty sequences when provided. The final partial row is
padded with `padding_value` (default `0`) unless `drop_last = true`. Empty
sequences contribute no separator or values; an all-empty input returns shape
`{0, length}`. Output is detached under no-grad and input tensors are not
modified. `return_lengths = true` additionally returns an int64 `{rows}` valid-token
count tensor, and `return_mask = true` returns a bool `{rows, length}` valid-token
mask (true for non-padding slots). `return_document_ids = true` additionally
returns an int64 `{rows, length}` tensor with one-based document IDs for each
nonempty input sequence in input order and `0` for padding slots; empty
sequences do not consume an ID, and an inserted separator belongs to the
preceding document (EOS-style boundary). `return_position_ids = true`
additionally returns an int64 `{rows, length}` tensor with one-based positions
within each document; separators receive the next position of the preceding
document, new documents restart at `1`, and padding slots are `0`. Requested
optional results are returned in the order output, lengths, mask, document IDs,
position IDs. With all options enabled the return order is output, lengths,
mask, document IDs, position IDs.

For packed causal-LM training, build shifted inputs/targets from adjacent
columns and use `document_mask` with per-document position IDs. Targets that
cross a document boundary (`target_document ~= input_document`), padding
targets, and separator predictions are not same-document next-token targets:
mask them (for example with `cross_entropy(..., { ignore_index = ... })`) or
supervise separator/EOS boundaries explicitly. `tests/nn/packed_documents_test.lua`
verifies packed-vs-unpacked loss, gradient, and AdamW parity with intra-document
attention, reset positions, and boundary masking, plus a negative control
showing cross-document target supervision changes the objective;
`benchmarks/stage4/packed_lm.lua` applies the same masking.

## `sm.data.document_mask(document_ids, options)`

Builds an intra-document attention mask from an int32 or int64 tensor of
non-negative exact document IDs with shape `{time}` or `{batch, time}`. ID `0`
denotes padding or a non-document slot and blocks every pair involving that
position. Same nonzero document IDs are allowed; `causal = true` (the default)
additionally allows only keys at or before each query position, while
`causal = false` allows bidirectional attention within each document. Returns a
float32 mask on the input device with shape `{time, time}` or
`{batch, time, time}` using Snowmoon's attention-mask convention: `0` allows and
`1` blocks. The built-in mask is dense (`O(batch * time^2)` storage), is eager-only,
and rejects calls inside `sm.jit` and `sm.remat`; use it with
`nn.Attention`, `nn.scaled_dot_product_attention`, or transformer masks.

## `sm.data.cycle(source, options)`

Repeats a checkpointable source a positive exact integer number of times.

- `options.times` defaults to `1` and must be a positive exact integer.
- The cursor stores the cycle index and wrapped source cursor; validation
  rejects out-of-range cycles and delegates source cursor validation.
- The derived fingerprint includes `times` and the wrapped source fingerprint;
  `close()` is idempotent and delegates when available. Empty sources terminate
  immediately without looping.

## `sm.data.tsv(path, options)`

Opens a tab-delimited CSV source with delimiter fixed to `"\t"`. Accepts all
CSV options such as `header`, `quote`, `skip_blank`, `max_line_bytes`,
`max_columns`, `trim_whitespace`, and `comment`; passing a non-tab `delimiter`
raises an error.


## `sm.data.filter_map(source, options)`

Wraps a checkpointable source with a predicate and map transform: records
passing the boolean `predicate` are transformed by `map`, which must return a
non-nil value. Requires nonempty `filter_id` and `map_id`; the derived
fingerprint is `filter-map-v1:<filter_id>:<map_id>:<source-fingerprint>` and
cursor validation/delegation follow filter/map contracts.

## `sm.data.select(source, options)`

Selects records by a dense array of positive one-based source positions,
preserving the given order and duplicates. Fingerprint
`select-v1:indices=<comma-separated>:<source-fingerprint>`; cursor validation
delegates to the wrapped source. Out-of-range positions raise when read;
descending positions rescan from the source initial cursor, so ascending
indices are O(n) while arbitrary order remains correct and resumable.

## `sm.data.take(source, count)`

Returns a slice source with offset zero and the given non-negative exact
integer `count` as its limit. `sm.data.limit` is an alias.


## `sm.data.skip(source, count)`

Returns a slice source that skips the given non-negative exact integer number
of leading records, with no limit.


## `sm.data.chain(...)`

Concatenates one or more checkpointable record sources in order. Accepts
source arguments or one dense array of sources. The cursor stores the current
source index and delegated inner cursor; validation rejects out-of-range
indices and delegates source cursor checks. The derived fingerprint records
all source fingerprints; `close()` is idempotent and closes all sources.


## `sm.data.zip(...)`

Tuples records from one or more sources in order, terminating when any source
ends. Accepts source arguments or one dense array of sources. The cursor stores
one delegated cursor per source; validation rejects mismatched cursor counts and
delegates each source's validation. The fingerprint records all source
fingerprints; `close()` closes all sources idempotently.


## `sm.data.interleave(...)`

Round-robins records across one or more checkpointable sources, skipping
sources once exhausted and terminating when all are done. Accepts source
arguments or one dense array. Cursor stores source index, per-source cursors,
and done flags; validation delegates source validation. Fingerprint combines
all source fingerprints; `close()` closes all sources idempotently.

## `sm.data.enumerate(source)`

Wraps a source so each record is emitted as `{ index = n, value = record }`
with one-based sequential indices stored in the cursor. Fingerprint
`enumerate-v1:<source-fingerprint>`; cursor validation delegates to the wrapped
source and rejects negative/non-integer indices.


`sm.data.concat(...)` is an alias for `sm.data.chain(...)`.


## `sm.data.json(path, options)`

Reads a JSON file containing a top-level array and exposes its entries as a
checkpointable array source. Nested arrays/objects are copied to plain Lua
tables with `null` preserved as `json.null`. Options accept `max_depth`. Files
with the gzip magic bytes are decompressed through system zlib (decompressed
content digest, `array-v1:json-gzip-v1:<content-digest>`); plain files use
`array-v1:json-v1:<content-digest>`.


## `sm.data.repeat_each(source, options)`

Repeats every source record a fixed number of times (`options.times`, default
`1`, positive exact integer) without materializing record values. Cursor state
stores source/next-source cursors and remaining repeat count; validation rejects
invalid repeat state. Fingerprint `repeat-each-v1:times=<n>:<source-fingerprint>`.


## `sm.data.window(source, options)`

Yields dense arrays of `size` consecutive records sliding by `stride`
(default `1`). `drop_last` defaults to `true`, discarding a partial final
window; set `drop_last = false` to yield one final partial window before EOF.
Cursor stores the window start source cursor and validates through the wrapped
source. Fingerprint
`window-v1:size=<size>:stride=<stride>[:drop_last=0]:<source-fingerprint>`.


## `sm.data.flat_map(source, options)`

Expands each source record through `map(record)`, which must return a dense array
of zero or more output records. Cursor state tracks expansion position and
source/next-source cursors without materializing outputs; validation rejects
invalid expansion cursors and changed expansions. Fingerprint
`flat-map-v1:<map_id>:<source-fingerprint>`.
