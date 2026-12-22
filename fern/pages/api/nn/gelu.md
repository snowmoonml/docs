---
title: "sm.nn.gelu"
---

```lua
sm.nn.gelu(input, approximation)
sm.nn.GELU(approximate)
```

Applies a Gaussian error linear unit elementwise.

## Parameters

`approximation` defaults to `tanh`. Pass `none` for the erf-based calculation.
`sm.nn.GELU(approximate)` wraps the same function in a parameter-free module;
its field stores the chosen approximation.

## Returns

A tensor of the input shape. Eligible exact CUDA GELU can store the result in BF16 under autocast.
