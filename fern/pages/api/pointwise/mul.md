---
title: "sm.mul"
---

```lua
sm.mul(a, b)
sm.multiply(a, b)
Tensor:mul(b)
```

Elementwise product.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [mul_](/api/pointwise/mul-inplace) for the in-place form.


`sm.multiply` is an alias for `sm.mul`.
