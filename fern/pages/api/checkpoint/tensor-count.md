---
title: "sm.checkpoint.tensor_count"
---

```lua
sm.checkpoint.tensor_count(path, options)
```

Returns the number of named tensors in a single or sharded Safetensors file
without loading tensor payloads. Options match `tensor_names`.
