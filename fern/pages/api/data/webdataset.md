---
title: "sm.data.webdataset"
---

```lua
sm.data.webdataset(shards, options)
```

Creates a checkpointable sequential source for local WebDataset `.tar` shards.

- `shards` is one tar path or a non-empty dense array of tar paths, read in the
  supplied order. Paths may include WebDataset-style brace patterns: numeric
  ranges such as `shard-{0000..0007}.tar` (zero padding preserved, descending
  ranges supported) and comma alternatives such as `part-{a,b}.tar`. Duplicate
  expanded paths and malformed patterns raise explicit errors.
- Regular files are grouped by sample key (the basename before its first dot;
  files without a dot use the key `data`). Fields with the same key are returned
  together as `{ __key__ = key, txt = "...", json = "..." }`; duplicate fields
  raise an explicit error.
- Basic POSIX ustar headers are checksum-validated. PAX extended path/size
  records and GNU long-name records are supported; truncated entries,
  unsupported entry types, and malformed headers raise explicit errors.
- The content fingerprint covers every shard's bytes and shard count; an
  optional `fingerprint` option supplies an externally verified immutable
  identity. Relocated identical shards resume streams with matching identity.
  `source:read(cursor)` returns the sample and next cursor, `source:close()`
  releases cached shard handles, and later source calls raise a closed-source
  error.
- Composes with `sm.data.stream`, `sm.data.shuffle`, and checkpoint state
  save/restore like other sequential sources.
