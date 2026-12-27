---
title: "sm.data.npy"
---

```lua
sm.data.npy.read(path, options)
sm.data.npy.write(path, value, options)
sm.data.npy.read_npz(path, options)
sm.data.npy.write_npz(path, values, options)
```

Reads and atomically writes NumPy `.npy` arrays as Snowmoon tensors.

- `sm.data.npy.read(path, options)` reads little-endian `.npy` v1.0, v2.0,
  and v3.0 files and returns a CPU tensor by default. `options` accepts
  `device`, `dtype`, and boolean `mmap`; specifying `dtype` casts the loaded
  values before returning them. `path` must be a nonempty string without NUL
  bytes. `mmap = true` returns a read-only zero-copy CPU tensor mapped from
  the file for aligned native `<f4`, `<f8`, `<i4`, `<i8`, and `|b1` payloads
  (mapping lifetime is retained by the tensor); widened/half descriptors or
  misaligned payloads fall back to a copied tensor, and any requested
  dtype/device conversion still returns a converted copy.
- Supported descriptors are `<f2` (widened to `float32`), `<f4` (`float32`),
  `<f8` (`float64`), `<i1`/`<i2` (widened to `int32`), `<i4` (`int32`), `<i8`
  (`int64`), `|u1`/`|u2` (widened to `int32`), `|u4` (widened to `int64`), and
  `|b1`/`|?` (`bool`), with matching `>` big-endian descriptors byte-swapped
  into little-endian order on load. Scalar `()`, empty shapes, and
  Fortran-order arrays (reordered into C order) are supported. Malformed
  headers, truncated payloads, trailing bytes, unsupported descriptors, and
  payload sizes that do not match the declared shape are rejected explicitly.
- `sm.data.npy.write(path, value, options)` writes contiguous `float32`,
  `float64`, `float16`, `int32`, `int64`, or `bool` tensors as `.npy` files
  (little-endian C order by default), automatically switching to v2.0 headers
  for shapes whose serialized header exceeds the v1 length limit.
  `options.byte_order = "big"` writes big-endian `>` descriptors and
  byte-swapped payloads; `options.fortran_order = true` writes column-major
  layouts with matching headers. Non-contiguous or CUDA tensors are copied to
  a contiguous CPU buffer first; the source tensor is not modified. `bfloat16`
  is rejected explicitly because NumPy has no native bfloat16 descriptor. The
  write is staged to a sibling temporary file and atomically published;
  existing files are preserved unless `options.overwrite = true` is supplied.
  The resolved destination path is returned. `options.gzip = true` accepts
  `options.compression_level` from 0 through 9 (default 6) for gzip output.
- Unknown options and invalid option types raise explicit errors. Both
  helpers are eager-only and rejected during JIT capture/replay.

Files whose first two bytes are the gzip magic are decompressed transparently
through system zlib; `mmap = true` falls back to a copied tensor for compressed
files. `sm.data.npy.write(path, value, { gzip = true })` writes atomic gzip-
compressed NPY output through system zlib with the same overwrite protection.

- `sm.data.npy.read_npz(path, options)` reads NumPy `.npz` archives using
  stored ZIP method 0 and raw-deflate method 8 (through system zlib) and
  returns a table mapping entry names (with the trailing `.npy` removed) to
  tensors. `options` accepts `device`, `dtype`, and boolean `with_comment`
  (when true returns the ZIP archive comment as a second value). Pass `names` as a dense
  array of keys to load, and `max_bytes` to cap the total uncompressed size
  of the selected entries, including their NPY headers. The reader checks
  archive metadata for every entry and verifies CRC32 for selected payloads.
  It supports ZIP32 data descriptors and NumPy's local ZIP64 size fields
  for small members. ZIP64 central directories and encrypted entries are
  rejected.
- `sm.data.npy.write_npz(path, values, options)` atomically writes a plain
  table of named tensors as a deterministic `.npz` archive with ZIP32 CRC32
  headers and overwrite protection. It writes one member at a time and marks
  valid Unicode names as UTF-8. `options.comment` writes an optional ZIP
  archive comment (up to 65535 bytes). `options.compressed = true` writes raw
  deflate method-8 entries with `options.compression_level` from 0 through 9
  (default 6); the default uses stored method 0. `options.fortran_order` and
  `options.byte_order` select member layout/endianness using the same
  semantics as `write`. `bfloat16` entries and unknown options are rejected.
