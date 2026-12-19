---
title: "sm.add"
---

```lua
sm.add(a, b)
Tensor:add(b)
```

Elementwise sum.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [add_](/api/pointwise/add-inplace) for the in-place form.
