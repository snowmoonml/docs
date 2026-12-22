---
title: "sm.checkpoint.write_tensors"
---

```lua
sm.checkpoint.write_tensors(path, tensors, options)
```

Writes named tensors as one Safetensors file. Use it to export a model state after renaming or transforming tensors for another framework.

## Parameters

- `path` specifies the output file.
- `tensors` is a plain table mapping string names to tensors. Views are written in logical row-major order. The name `__metadata__` is reserved.
- `options.metadata` is an optional table of string keys and values.
- `options.overwrite` allows replacing an existing file and defaults to `false`.

## Returns

No values. The file is published atomically.
