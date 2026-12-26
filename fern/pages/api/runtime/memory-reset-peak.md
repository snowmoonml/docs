---
title: "sm.memory.reset_peak"
---

```lua
sm.memory.reset_peak()
```

Resets the CUDA allocator's high-water marks for the pool and each size bin.

## Returns

No values. Requests, reserved bytes, cache, and device allocation counters are
unchanged; peak allocated/requested/reserved bytes become the current live
values, and each bin's `peak_live_blocks` becomes its current `live_blocks`.
Eager only (`capture`/replay rejection).
