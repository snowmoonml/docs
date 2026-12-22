---
title: "sm.nn.LayerNorm"
---

```lua
sm.nn.LayerNorm(width, epsilon, device, use_bias)
sm.nn.LayerNorm(width, options)
```

Normalizes each row along its final axis, then applies learned scale and optional bias.

## Parameters

The final input extent must match `width`. `epsilon` defaults to `1e-5` and must be positive and finite. `device` defaults to `cpu`. `use_bias` defaults to `true`.

The options form accepts `epsilon`, `device`, `weight`, and `bias`. Supply FP32 leaf tensors of shape `{width}` to register the exact tensors with their existing gradient tracking. Device defaults to that of a supplied tensor. Set `bias = false` for scale-only normalization.

## Returns

A callable Module with shape-preserving output. Its weight starts at one and its optional bias at zero.
