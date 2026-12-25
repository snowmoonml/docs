---
title: "sm.le"
---

```lua
sm.le(a, b)
sm.less_equal(a, b)
Tensor:le(b)
```

Tests whether `a <= b` elementwise.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A floating mask tensor of 0 and 1 values (same floating dtype as the operands, or float64/float32 after integer/boolean conversion). Comparison outputs carry no gradient to their inputs.


`sm.less_equal` is an alias for `sm.le`.
