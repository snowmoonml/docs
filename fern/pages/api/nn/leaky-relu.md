---
title: "sm.nn.LeakyReLU and sm.nn.leaky_relu"
---

```lua
sm.nn.LeakyReLU(negative_slope)
sm.nn.leaky_relu(input, negative_slope)
Tensor:leaky_relu(negative_slope)
```

Applies a leaky rectified linear unit: values below zero are multiplied by `negative_slope`, while nonnegative values pass through unchanged.

## Parameters

`negative_slope` is a finite number and defaults to `0.01`. `LeakyReLU` validates the slope when constructed; the functional and method forms validate on call.

## Returns

The module is parameter-free and callable on a floating tensor. The functional and method forms return a tensor with the input shape, dtype, and device. Composed from `where`, `lt`, and `mul`, with autograd and JIT support.
