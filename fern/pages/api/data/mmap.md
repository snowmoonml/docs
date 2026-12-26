---
title: "sm.data.mmap"
---

```lua
sm.data.mmap(path, options)
```

Opens a POSIX read-only memory-mapped file as a checkpointable source of
fixed-size binary records. Requires macOS or Linux (`mmap`/`munmap`).

## Parameters

- `path`: local file path.
- `options.record_size` (required): positive exact record length in bytes.
- `options.offset` (default `0`): non-negative exact starting byte offset.
- `options.count`: optional exact record count; defaults to the number of full
  records after `offset`. When omitted, unaligned trailing bytes raise unless
  `drop_last = true` drops the partial record. Explicit `count` must fit in the
  file (`offset + count * record_size <= file size`).
- `options.drop_last` (default `false`): whether to ignore a trailing partial
  record when `count` is omitted.
- `options.fingerprint`: optional nonempty external identity token; otherwise
  the mapped record region is hashed with the streaming polynomial fingerprint.

## Returns

A source implementing `fingerprint()`, `initial_cursor()`,
`validate_cursor(cursor)`, `read(cursor)`, `tensor(index, options)`, and
`close()`. Cursors are zero-based record indices; `read` returns
`bytes, next_cursor` or `nil` at EOF. Tensor options are `dtype` (default
`float32`) and `shape` (default `{record_size / dtype.bytes}`); the shape and
dtype must exactly consume `record_size`. Tensor views are read-only CPU
aliases into the mapping and keep the mapping alive after `source:close()`
until the last view is garbage-collected. The source itself is little-endian
on supported hosts. Capacity/offset/record validation is atomic; closed
sources reject further reads and views.

Memory-mapped sources integrate with `sm.data.stream` for batching,
collation, checkpoint restore, and mapping/filter wrappers.
