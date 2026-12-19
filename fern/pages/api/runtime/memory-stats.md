---
title: "sm.memory.stats"
---

```lua
sm.memory.stats()
```

Reads the CUDA allocator's counters.

## Returns

A table with the following fields. This call initializes the backend if needed.

| Field | Meaning |
| --- | --- |
| `requested_bytes` | Unrounded bytes in live requests. |
| `allocated_bytes` | Capacity of live blocks, including rounding. |
| `reserved_bytes` | Capacity of all blocks held by the pool. |
| `cached_bytes` | Reserved bytes available for reuse. |
| `peak_requested_bytes`, `peak_allocated_bytes`, `peak_reserved_bytes` | High-water marks for the corresponding counters. |
| `limit_bytes` | Configured pool cap or nil. |
| `cache_hits`, `device_allocations`, `device_frees` | Counts of reused blocks, driver allocations, and driver frees. |
| `released_bytes` | Bytes returned to the driver. |
| `pressure_retries` | Retries after driver memory allocation failures. |
| `proactive_collections`, `pressure_collections` | Collections before an expected shortage and collections triggered by allocation failures. |
| `limit_rejections` | Requests rejected by the pool cap. |
