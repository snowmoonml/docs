---
title: "sm.eq"
---

```lua
sm.eq(a, b)
Tensor:eq(b)
```

Elementwise equality.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

An FP32 tensor of 0 and 1 values. Comparison outputs carry no gradient to their inputs.
