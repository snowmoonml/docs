---
title: "sm.checkpoint.write_tensors"
---

```lua
sm.checkpoint.write_tensors(path, tensors, options)
```

Writes named tensors as one Safetensors file, or as a sharded Safetensors
checkpoint when `path` ends in `.safetensors.index.json`. Use it to export or
reshard a model state after renaming or transforming tensors for another
framework.

## Parameters

- `path` specifies the output file. A `.safetensors.index.json` path writes
  shards next to the index and a
  `weight_map`/`metadata.total_size` index readable by
  `read_tensors`/`with_tensors`/`load_weights`.
- `tensors` is a plain table mapping string names to tensors. Views are written
  in logical row-major order. The name `__metadata__` is reserved. Sharded
  writes require at least one tensor and preserve each tensor whole in
  deterministic sorted-name greedy shard order.
- `options.metadata` is an optional table of string keys and values. For sharded
  output, `metadata.total_size` may be present as a non-negative integer (for
  example from a previous `read_tensors` call) and is recomputed; other values
  must be strings.
- `options.max_shard_size` (sharded paths only) is a positive exact integer
  payload limit in bytes; default `10 GiB` (`10 * 1024^3`). A tensor larger than
  the limit occupies its own shard.
- `options.overwrite` allows replacing an existing file or index and defaults
  to `false`. Sharded writes without overwrite use
  `stem-00001-of-NNNNN.safetensors` names. With overwrite, each publication
  writes fresh shard names and atomically replaces the index after every shard
  is ready. Readers with the previous index can still open its shards, which
  remain on disk. Use `weight_map` to locate the current generation's shards.

If a sharded write fails before the index becomes visible, Snowmoon removes
the shards created by that attempt. The index can already be visible when
the final directory sync fails. Reopen it to identify the active generation
before retrying. A later write to the same index can reclaim shards from an
interrupted attempt that had yet to reach index publication. It keeps shards
if the interruption occurred during index publication, when the index may
already have been visible. If retained shards block a retry,
`overwrite = true` writes a fresh generation.

## Returns

No values. Each file is published atomically (shards first, then the index).
