---
title: "Metal and ROCm runtime"
---

```lua
sm.metal.is_available()
sm.metal.synchronize()
sm.metal.stats()
sm.metal.set_memory_limit(bytes_or_nil)
sm.rocm.is_available()
sm.rocm.synchronize()
sm.rocm.stats()
sm.rocm.info()
```

Availability checks return `true` or `false, reason`. Synchronization
waits for device work before host timing or inspection.

| Runtime | Memory and device information |
| --- | --- |
| Metal | `stats()` reports current and peak driver allocation, memory limit, pressure collections, limit rejections, and command buffer submissions. `set_memory_limit(bytes_or_nil)` sets the allocation ceiling in bytes. Pass `nil` to restore the recommended default. |
| ROCm | `stats()` reports `allocated_bytes` and `peak_allocated_bytes`. `info()` returns `gpu` and `hip_version` for the first visible AMD GPU. |

Apple Metal has a verified FP32 training subset. AMD ROCm is experimental
and GPU validation is deferred. [Platform and feature support](/support)
