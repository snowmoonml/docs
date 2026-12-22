---
title: "sm.ge"
---

```lua
sm.ge(a, b)
Tensor:ge(b)
```

Elementwise non-strict greater-than comparison.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes broadcast from trailing axes.

## Returns

An FP32 tensor of 0 and 1 values. Unordered inputs such as NaN yield 0. Comparison outputs carry no gradient to their inputs.
