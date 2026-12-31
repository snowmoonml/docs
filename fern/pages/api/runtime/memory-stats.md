---
title: "sm.memory.stats"
---

```lua
sm.memory.stats(device)
```

Reads allocator counters. With no argument or `device = "cuda"`, reads the CUDA allocator counters. With `device = "cpu"`, returns CPU tensor storage accounting with `backend = "cpu"`, `allocated_bytes`, `peak_allocated_bytes`, `allocations`, `live_allocations`, and `frees` (the same counters reported by `sm.diagnostics.memory("cpu")`).

## Returns

For CUDA, a table with the following fields (this call initializes the backend if needed). CPU returns the counters described above.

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
| `proactive_collections` | Collections on a cache miss when live bytes cross the allocator's growth threshold or the request would exceed the pool cap or estimated free GPU memory. |
| `pressure_collections` | Collections triggered by a driver allocation failure when the request has yet to trigger collection. |
| `limit_rejections` | Requests rejected by the pool cap. |

For eligible CUDA cache misses, the allocator can collect before trying a new
driver allocation. After proactive collection, the growth allowance is the
larger of 128 MiB and one-sixteenth of live bytes, including the pending
allocation. The pool cap and estimated free device memory can trigger
collection sooner. Use `proactive_collections`, `pressure_collections`, and
`pressure_retries` together to distinguish preventive collection from
allocation failure recovery. See [CUDA inference benchmarking](/inference-benchmarks)
for interpreting peaks and collection counts across a run.
