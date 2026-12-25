---
title: "sm.checkpoint.tensor_info"
---

```lua
sm.checkpoint.tensor_info(path, name, options)
```

Reads one named Safetensors tensor and returns `{ shape, dtype, device }`
metadata without exposing the payload. Options match `read_tensor`.
