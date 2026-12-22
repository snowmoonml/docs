---
title: "sm.nn.ReLU"
---

```lua
sm.nn.ReLU()
sm.nn.relu(input)
Tensor:relu()
sm.nn.LeakyReLU(negative_slope)
sm.nn.leaky_relu(input, negative_slope)
Tensor:leaky_relu(negative_slope)
sm.nn.ELU(alpha)
sm.nn.elu(input, alpha)
Tensor:elu(alpha)
sm.nn.SELU()
sm.nn.selu(input)
Tensor:selu()
sm.nn.Sigmoid()
sm.nn.sigmoid(input)
sm.nn.Tanh()
sm.nn.tanh(input)
sm.nn.Identity()
```

Rectified, leaky, exponential, scaled exponential, sigmoid, and hyperbolic
tangent activations, plus the identity module.

## Parameters

`ReLU`, `SELU`, `Sigmoid`, `Tanh`, and `Identity` take no arguments.
`LeakyReLU` and `leaky_relu` accept a finite `negative_slope` (default `0.01`).
`ELU` and `elu` accept a finite `alpha` (default `1`). `SELU` and `selu` use
the standard scaled exponential constants `alpha = 1.6732632423543772` and
`scale = 1.0507009873554805`.

## Returns

Each module is parameter-free and callable on a floating tensor. The matching
lowercase function and Tensor method return the same shape, dtype, and device.
The functions are composed from existing registry operations, so they support
autograd and JIT tracing where the underlying operations do. `ReLU` uses the
derivative zero at zero. `Identity` returns its input unchanged.
