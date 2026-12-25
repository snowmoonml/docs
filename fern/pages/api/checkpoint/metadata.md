---
title: "sm.checkpoint.metadata"
---

```lua
sm.checkpoint.metadata(path, options)
```

Returns a copy of Safetensors metadata without reading tensor payloads. Single
files expose string metadata entries; sharded index files also include numeric
`total_size`. Options accept `float16 = "float32"` for reader compatibility.
