---
title: "sm.checkpoint.write_tensor"
---

```lua
sm.checkpoint.write_tensor(path, name, value, options)
```

Writes one named tensor to a single Safetensors file using `write_tensors`
options (`overwrite`, `metadata`). `name` must be a nonempty non-reserved
string and `value` must be a tensor.
