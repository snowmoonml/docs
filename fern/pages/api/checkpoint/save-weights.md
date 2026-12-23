---
title: "sm.checkpoint.save_weights"
---

```lua
sm.checkpoint.save_weights(path, model, options)
```

Saves a model's named parameters and persistent buffers. A path ending in
`.safetensors` writes a single Safetensors file; a path ending in
`.safetensors.index.json` writes sharded Safetensors files plus an index. Other
paths use a native checkpoint with one component named `model`.

## Parameters

- `path` specifies the output file.
- `model` supplies the model state.
- `options.overwrite` allows replacing existing files and defaults to `false`.
- Safetensors also accepts `options.metadata`, a table of string keys and
  values, and sharded paths accept `options.max_shard_size` in bytes (default
  `10 GiB`; each tensor stays whole in one shard).

## Returns

No values. Files are published atomically. The destination model can recreate
tied weights through its own module structure.
