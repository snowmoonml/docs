---
title: "sm.nn.SELU and sm.nn.selu"
---

```lua
sm.nn.SELU()
sm.nn.selu(input)
Tensor:selu()
```

Applies the scaled exponential linear unit with the standard constants `alpha = 1.6732632423543772` and `scale = 1.0507009873554805`.

## Returns

The module is parameter-free and callable on a floating tensor. The functional and method forms return a tensor with the input shape, dtype, and device and support autograd and JIT tracing.
