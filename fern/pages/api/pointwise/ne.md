---
title: "sm.ne"
---

```lua
sm.ne(a, b)
Tensor:ne(b)
```

Elementwise inequality.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes broadcast from trailing axes.

## Returns

An FP32 tensor of 0 and 1 values. NaN is not equal to any value, including itself, so `ne(NaN, NaN)` is 1. Comparison outputs carry no gradient to their inputs.
