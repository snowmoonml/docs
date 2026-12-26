---
title: "sm.memory.reset_peak"
---

```lua
sm.memory.reset_peak(device)
```

Resets allocator high-water marks. With no argument or `device = "cuda"`, it
resets the CUDA allocator's pool and per-size-bin peaks. With `device = "cpu"`,
it resets the CPU tensor peak allocation counter reported by
`sm.diagnostics.memory("cpu")`.

## Returns

No values. For CUDA, requests, reserved bytes, cache, and device allocation
counters are unchanged; peak allocated/requested/reserved bytes become the
current live values, and each bin's `peak_live_blocks` becomes its current
`live_blocks`. For CPU, `tensor_peak_allocated_bytes` becomes the current
`tensor_allocated_bytes`; cumulative allocation/free counts are unchanged.
Eager only (`capture`/replay rejection).
