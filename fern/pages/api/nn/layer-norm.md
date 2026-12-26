---
title: "sm.nn.LayerNorm"
---

```lua
sm.nn.LayerNorm(width, epsilon, device, use_bias)
sm.nn.LayerNorm(width, options)
sm.nn.layer_norm(input, options)
```

Normalizes each row along its final axis, then applies learned scale and optional bias.

## Parameters

The final input extent must match `width`. `epsilon` defaults to `1e-5` and must be positive and finite. `device` defaults to `cpu`. `use_bias` defaults to `true`.

The options form accepts `epsilon`, `device`, `dtype`, `weight`, `bias`, and
`affine`. `dtype` supports `"float32"`, `"float64"`, and `"bfloat16"`; supply
matching leaf tensors of shape `{width}` to register the exact tensors with
their existing gradient tracking. Device defaults to that of a supplied tensor.
Set `bias = false` for scale-only normalization, or `affine = false` to omit
weight and bias parameters entirely (plain normalization). The functional form
accepts `normalized_shape` (trailing shape or integer), `epsilon`, `weight`,
`bias`, and supports batched tensors, float64, and BF16 fallback.

## Returns

A callable Module with shape-preserving output. Its weight starts at one and its optional bias at zero.
