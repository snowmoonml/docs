---
title: "sm.checkpoint.read_tensor"
---

```lua
sm.checkpoint.read_tensor(path, name, options)
```

Reads one named tensor from a single or sharded Safetensors file. `name` must
be nonempty. Options accept `float16 = "float32"` plus per-tensor `shape`,
`source_dtype`, `dtype`, and `device` validation/conversion options matching
`read_tensors` reader semantics.
