---
title: Run on an NVIDIA GPU
description: Check CUDA readiness, choose precision, and inspect memory.
---

## Check your setup

Run this on the GPU host. See [platform and feature support](/support) for runtime requirements and tested configurations.

```sh
snowmoon doctor --require-cuda
```

If the report cannot find a complete toolkit, pass `--cuda-lib-dir DIR`. Put that option before the script when using `snowmoon run`. From the checkout, test the whole training path with `snowmoon run examples/quickstart.lua cuda`.

```lua
local sm = require("snowmoon")
local ok, reason = sm.cuda.is_available()
assert(ok, reason)
local x = sm.tensor({1, 2, 3}, nil, { device = "cuda" })
print((x * 2):to("cpu"):get(3)) -- 6
```

Construct inputs, model parameters, and targets on the same device. `:to(device)` copies a tensor and preserves its gradient path.

## Choose precision

| Setting | Effect |
| --- | --- |
| Default FP32 | Start here for a baseline. |
| `sm.matmul_precision("bfloat16", fn)` | Eligible FP32 matmuls use BF16 arithmetic with FP32 inputs and outputs. Put forward and backward inside the scope to apply the policy in both. |
| `sm.autocast("bfloat16", fn)` | Stores selected eager activations in BF16. The current policy covers eligible exact GELU and fused causal attention probabilities. |
| `sm.autocast({ activations = "bfloat16" }, fn)` | Adds eligible Linear and SiLU activations to the BF16 storage policy. |
| `sm.autocast("float16", fn)` | Runs eligible CUDA matrix products with FP16 operands and FP32 accumulation. Use [dynamic loss scaling](/api/optim/grad-scaler) for FP16 training. |

Both BF16 scopes require Ampere or newer. You can combine them. Compare validation loss, update time, and peak memory on your own workload before choosing a policy.

## Understand the memory report

`sm.memory.stats()` reports requested, allocated, and reserved bytes and their peaks. Requested bytes count active allocation requests. Allocated bytes include the allocator's rounding, and reserved bytes also include reusable cache blocks. `sm.memory.snapshot()` adds device-wide free and total memory.

`sm.memory.empty_cache()` returns unused blocks to the driver. Run `collectgarbage("collect")` before trimming if you have dropped Lua references and want their buffers to become eligible. `sm.memory.set_limit(bytes)` caps Snowmoon's pool. Driver and library allocations can use memory outside that pool.

For replaying activations during backward, see [Activation recomputation](/recomputation). To time updates or inspect kernel launches, follow [Benchmark and profile training](/performance). For prefill, decode, and request-level VRAM measurements, see [Benchmark CUDA inference](/inference-benchmarks).

For lower-level execution, see [streams and events](/api/runtime/cuda-streams),
[fixed-shape CUDA Graph replay](/api/runtime/cuda-graph), and
[NCCL process groups](/api/runtime/distributed).
