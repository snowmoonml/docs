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

A tensor of the input shape. Under `sm.autocast({ activations = ... })`, eligible
FP32 CUDA outputs for both the tanh and exact forms are cast to the selected
activation storage dtype while backward gradients remain FP32.
