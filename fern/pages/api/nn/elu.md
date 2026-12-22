---
title: "sm.nn.ELU and sm.nn.elu"
---

```lua
sm.nn.ELU(alpha)
sm.nn.elu(input, alpha)
Tensor:elu(alpha)
```

Applies the exponential linear unit: `x` for nonnegative values and `alpha * (exp(x) - 1)` for negative values.

## Parameters

`alpha` is a finite number and defaults to `1`. The exponential input is masked to nonpositive values before evaluation so unused positive positions cannot overflow.

## Returns

The module is parameter-free and callable on a floating tensor. The functional and method forms return a tensor with the input shape, dtype, and device and support autograd and JIT tracing.
