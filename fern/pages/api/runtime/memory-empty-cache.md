---
title: "sm.memory.empty_cache"
---

```lua
sm.memory.empty_cache()
```

Returns unused cached CUDA blocks to the device allocator.

## Returns

No values. Synchronizes before freeing cached blocks. Live tensor storage stays allocated.
