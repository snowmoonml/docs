---
title: "Check custom operators and gradients"
---

```lua
sm.testing.opcheck(operator, inputs, options)
sm.testing.gradcheck(fn, inputs, options)
sm.testing.profile(fn, ...)
sm.testing.profile_cuda(fn, ...)
sm.testing.profile_trace(report, options)
sm.profile(fn, ...)
sm.profile_cuda(fn, ...)
sm.profile_trace(report, options)
sm.testing.allclose(actual, expected, options)
sm.allclose(actual, expected, options)
Tensor:allclose(other, options)
```

The operator and gradient helpers return `true` on success and raise on
failure. They run on the supplied device using isolated tensor copies and
preserve the caller's input values and gradients. Functions should be
deterministic for the supplied inputs and avoid side effects outside those
tensors.

## Operator contract

Pass the callable returned by [`sm.register_op`](/api/autograd/register-op).
`opcheck` exercises eager dispatch and validates declared aliasing,
undeclared mutation, and the backward registration and result metadata
when a rule is present. Set `backward = false` to check just the forward
contract or `backward = true` to require the backward path.

## Numerical gradients

`gradcheck` compares the full first-order Jacobian of a function returning
one FP32 tensor against central finite differences. It also checks the
result of a zero upstream gradient. Choose small, smooth input cases
because each output element requires a backward pass. Dense argument
arrays may contain scalar settings and integer index tensors.

| Option | Default | Behavior |
| --- | --- | --- |
| `argnums` | All FP32 tensor arguments | One-based argument positions to perturb. Each must have independent, nonoverlapping storage. |
| `eps` | `0.002` | Perturbation scale, multiplied by `max(1, abs(input_value))`. |
| `atol` | `0.001` | Absolute error allowance. |
| `rtol` | `0.003` | Relative error allowance, scaled by the magnitude of the numerical estimate. |

```lua
local x = sm.tensor({ 0.2, -0.5, 0.75 })
sm.testing.gradcheck(function(value) return value * value end, { x })
```

## Profiling operations

`sm.profile` and `sm.profile_cuda` are top-level aliases of the corresponding
`sm.testing` helpers. `profile` runs a function in eager mode and returns a report followed by
the function's own return values. The report records CPU-clock call counts
and inclusive/exclusive milliseconds for registered Snowmoon operations,
including nested operations invoked by composites and backward passes.
Profiling is unavailable during capture/replay, and nested profiling is
rejected:

```lua
local report, output = sm.testing.profile(function()
    local x = sm.tensor({ 0.5, -1, 2, 4 }, { 2, 2 })
    return x * x + x
end)
for _, operation in ipairs(report.operations) do
    print(operation.name, operation.calls, operation.exclusive_ms, operation.inclusive_ms)
end
```

`total_cpu_ms` is the elapsed CPU clock time for the call and `total_calls`
sums every recorded operation call. `total_allocations` and
`total_allocated_bytes` count tensor storage allocations performed through the
engine allocator during the call; each operation reports its direct
`allocations`/`allocated_bytes` (nested operation allocations accrue to the
nested operation). `lua_heap_kb_before`, `lua_heap_kb_after`, and
`lua_heap_kb_delta` report Lua heap samples around the profiled call (sampling
does not force collection and excludes allocator/cache reservations).
`tensor_allocated_bytes_before`/`tensor_allocated_bytes_after`/
`tensor_allocated_bytes_delta`, `tensor_peak_allocated_bytes_before`/
`tensor_peak_allocated_bytes_after`, and `tensor_allocations_before`/
`tensor_allocations_after` report process-wide CPU tensor storage counters
around the call. Each report also carries an `events` array with one
`{ name, start_ms, duration_ms, depth, allocations, allocated_bytes }` record
per timed operation call. `sm.testing.profile_trace(report, options)` (also
`sm.profile_trace(report, options)`) serializes those events to a Chrome Trace
JSON string with `traceEvents` complete (`X`) events in microseconds and
`displayTimeUnit = "ms"`; it validates report event fields and raises explicit
errors for malformed reports. By default it also appends two
`snowmoon.memory` counter (`C`) events with before/after Lua heap, CPU tensor
storage allocated/peak/allocations, and CUDA allocator snapshot counters when
present; pass `{ memory = false }` to export only operation timeline events. Parallel asynchronous GPU work is not included
in CPU-clock timings; synchronize explicitly before timing GPU segments.

## CUDA event profiling

`profile_cuda` runs an eager function on the current CUDA stream and returns a
report followed by the function's results. It records timing CUDA events around
each registered operation and the whole call, synchronizes the stream once, and
reports per-operation call counts and inclusive/exclusive GPU milliseconds in
`operations` plus `total_gpu_ms`, CPU launch wall time `total_cpu_ms`, and tensor-allocation
totals/direct per-op `allocations`/`allocated_bytes`, plus
`lua_heap_kb_before`/`lua_heap_kb_after`/`lua_heap_kb_delta`, process CPU tensor
storage counters (`tensor_allocated_bytes_before`/`_after`/`_delta`,
`tensor_peak_allocated_bytes_before`/`_after`, and
`tensor_allocations_before`/`_after`), and CUDA allocator snapshot tables
`memory_before`/`memory_after` (allocated/reserved/peak counters reported by
the CUDA allocator) captured around the call. Metadata/view operations
report zero GPU time without recording events, avoiding view-event overhead in
the timeline; `report.events` and `sm.profile_trace(report)` include the timed
GPU operations and memory counter snapshots. Event-recording overhead makes very small
kernels appear larger; use it to compare relative GPU costs and nested op
shares, not as a grader threshold. Nested profiling and capture/replay are
rejected.


`allclose` compares two CPU/GPU tensors with finite non-negative `rtol`
(default `1e-5`) and `atol` (default `1e-8`), requiring matching shapes and
handling NaNs as equal only when both values are NaN.
