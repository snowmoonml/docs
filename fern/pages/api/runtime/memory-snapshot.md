---
title: "sm.memory.snapshot"
---

```lua
sm.memory.snapshot()
```

Combines CUDA pool counters, block sizes, and device memory information.

## Returns

A table with `pool` (as in [stats](/api/runtime/memory-stats)), `bins` keyed by block capacity in bytes, and `device` with `free_bytes` and `total_bytes`. Each bin reports `live_blocks`, `cached_blocks`, `peak_live_blocks`, and `fresh_allocations`.
