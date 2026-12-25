---
title: "sm.checkpoint.has_tensor"
---

```lua
sm.checkpoint.has_tensor(path, name, options)
```

Returns whether a named tensor exists in a single or sharded Safetensors file
without reading tensor payloads. `name` must be a nonempty string; options
accept `float16 = "float32"`.
