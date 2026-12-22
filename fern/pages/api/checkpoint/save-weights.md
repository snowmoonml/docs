---
title: "sm.checkpoint.save_weights"
---

```lua
sm.checkpoint.save_weights(path, model, options)
```

Saves a model's named parameters and persistent buffers. A path ending in `.safetensors` writes a single Safetensors file. Other paths use a native checkpoint with one component named `model`.

## Parameters

- `path` specifies the output file.
- `model` supplies the model state.
- `options.overwrite` allows replacing an existing file and defaults to `false`.
- Safetensors also accepts `options.metadata`, a table of string keys and values.

## Returns

No values. The file is published atomically. The destination model can recreate tied weights through its own module structure.
