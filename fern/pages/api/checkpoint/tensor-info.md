---
title: "sm.checkpoint.tensor_info"
---

```lua
sm.checkpoint.tensor_info(path, name, options)
```

Reads the header for one named Safetensors tensor and returns
`{ shape, dtype, device }`. For a sharded checkpoint, this validates the
index and reads the owning shard's header. Options match `read_tensor`.
The returned dtype and device describe the requested result. The query
reads only headers, including when `mmap = true` or a target device is set.
