---
title: Recompute activations
description: Trade additional compute for fewer saved activations during backward.
---

Use `sm.remat(fn)` around an eager region whose saved intermediate tensors take substantial memory. It runs the region again in backward.

```lua
local sm = require("snowmoon")
local block = sm.remat(function(x, weight, seed)
    local activated = sm.nn.gelu(x, "none")
    return sm.nn.dropout(activated:matmul(weight:transpose(1, 2)), 0.2, seed)
end)

local x = sm.tensor({1, 2, 3, 4}, {2, 2}, { requires_grad = true })
local weight = sm.tensor({1, 0, 0, 1}, {2, 2}, { requires_grad = true })
block(x, weight, 1337):sum():backward()
```

Pass trainable tensors and changing inputs explicitly. Supply a seed for dropout and immutable keys for random tensor draws. Keep captured constants and Lua state stable between forward and backward. Regions return one floating-point tensor and support first-order gradients, forward-mode `sm.jvp`, and composition with `sm.grad` in either order, including Hessian-vector products; if an outer reverse pass tracks a primal or tangent, forward-mode remat transparently uses the ordinary differentiable graph. Nested remat, custom operator or backward callbacks, and in-place writes raise errors inside a tracked region.

## Built-in choices

`sm.nn.gelu_linear(x, weight, bias)` combines exact GELU with the following projection and can replay GELU without adding another matmul. `sm.remat_scope("auto", fn, ...)` selects eligible GELU projections and CUDA LayerNorm using a size threshold. Set `min_bytes` in the options table to change the default of 1 MiB. Explicit modes are `off`, `auto`, `gelu`, `relu`, `silu`, `batch_norm`, `layer_norm`, `rms_norm`, `group_norm`, `normalize`, `softmax`, and `attention`; automatic selection is opt-in and covers those built-in regions. The optional `report` table counts each selected region by mode name. `rms_norm` wraps eligible eager tracked CUDA RMSNorm normalization calls as explicit replay regions (saving inputs/weights and replaying on backward) using a byte estimate from input plus weight storage; no-grad/higher-order/JIT capture and replay paths fall back transparently. `normalize` wraps eligible eager tracked CUDA `sm.nn.normalize`/`sm.nn.Normalize` Lp-normalization calls with an input-byte estimate and transparent fallback gates, reporting under `normalize`. `softmax` similarly wraps eligible eager tracked CUDA `sm.nn.softmax`/`sm.nn.log_softmax`, tensor/module wrappers, and the softmax calls used by direct CUDA scaled-dot-product attention when not already inside attention replay, using input-storage bytes; all fallback gates remain transparent. In `attention` mode, non-cached eager feed-forward scaled-dot-product attention calls are wrapped as explicit remat regions with Q/K/V, mask, and bias passed as arguments; its memory estimate uses the score tensor size, cached/KV-cache paths stay ordinary, and no-grad/higher-order/JIT capture paths fall back transparently.

The Shakespeare example exposes `--remat off|gelu|auto`. Compare the peak **allocated** and **reserved** values separately. At 1,024 tokens on the A10G, GELU and auto each saved 192 MiB of reservation with the same peak allocated memory. [Benchmark and reproduction commands](https://github.com/snowmoonml/snowmoonml/blob/main/benchmarks/shakespeare_char/README.md#activation-recomputation-at-1024-tokens)
