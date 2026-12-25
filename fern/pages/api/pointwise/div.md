---
title: "sm.div"
---

```lua
sm.div(a, b)
sm.divide(a, b)
sm.true_divide(a, b)
Tensor:div(b)
```

Elementwise quotient `a / b`.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [div_](/api/pointwise/div-inplace) for the in-place form.
