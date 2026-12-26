---
title: "sm.memory.snapshot"
---

```lua
sm.memory.snapshot(device)
```

Combines allocator counters, block sizes, and device information. With no argument or `device = "cuda"`, returns CUDA pool counters, block sizes, and device memory information. With `device = "cpu"`, returns `{ backend = "cpu", pool = sm.memory.stats("cpu"), bins = {}, device = { available = false } }`.

## Returns

For CUDA, a table with `pool` (as in [stats](/api/runtime/memory-stats)), `bins` keyed by block capacity in bytes, and `device` with `free_bytes` and `total_bytes`. Each bin reports `live_blocks`, `cached_blocks`, `peak_live_blocks`, and `fresh_allocations`.
