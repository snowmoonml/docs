---
title: "sm.nn.LayerNorm"
---

```lua
sm.nn.LayerNorm(width, epsilon, device, use_bias)
```

Normalizes each row along its final axis, then applies learned scale and optional bias.

## Parameters

The final input extent must match `width`. `epsilon` defaults to `1e-5` and must be positive and finite. `device` defaults to `cpu`. `use_bias` defaults to `true`.

## Returns

A callable Module with shape-preserving output. Its weight starts at one and its optional bias at zero.
