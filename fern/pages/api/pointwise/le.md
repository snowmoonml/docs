---
title: "sm.le"
---

```lua
sm.le(a, b)
Tensor:le(b)
```

Tests whether `a <= b` elementwise.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

An FP32 tensor of 0 and 1 values. Comparison outputs carry no gradient to their inputs.
