---
title: "sm.checkpoint.read_tensor"
---

```lua
sm.checkpoint.read_tensor(path, name, options)
```

Reads one named tensor from a single or sharded Safetensors file. `name` must
be nonempty. Set `mmap = true` for a read-only zero-copy view when the payload
is aligned and uses the native CPU dtype. Options also accept
`float16 = "float32"` and the `shape`, `source_dtype`, `dtype`, and `device`
options described under `with_tensors`.
