---
title: "sm.nn.Attention"
---

```lua
sm.nn.Attention(width, options)
layer(input, dropout, seed)
```

Constructs causal self-attention with learned Q, K, V and output projections.

## Parameters

`options.heads` and `options.context` are required. Head count must divide `width`. Options include `seed`, `device` (default CPU), `bias` (default enabled), and `tiled_attention` (default off). Forward takes input shaped `{batch, time, width}` with positive batch and time and `time <= context`. Optional `dropout` is a probability with a seed, or a callback applied to attention weights.

## Returns

A callable Module with output shape equal to the input shape.

## Errors

`tiled_attention = true` requires an Ampere-or-newer CUDA device and head width 64. The tiled training kernel uses BF16 internally with FP32 output and applies when recording gradients outside capture with numeric dropout or no dropout.
