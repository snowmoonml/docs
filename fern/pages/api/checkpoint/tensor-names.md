---
title: "sm.checkpoint.tensor_names"
---

```lua
sm.checkpoint.tensor_names(path, options)
```

Returns a sorted array of tensor names from a single or sharded Safetensors
file without reading tensor payloads. Options accept `float16 = "float32"` for
reader compatibility with `read_tensors`.
