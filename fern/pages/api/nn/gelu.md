---
title: "sm.nn.gelu"
---

```lua
sm.nn.gelu(input, approximation)
```

Applies a Gaussian error linear unit elementwise.

## Parameters

`approximation` defaults to `tanh`. Pass `none` for the erf-based calculation.

## Returns

A tensor of the input shape. Eligible exact CUDA GELU can store the result in BF16 under autocast.
