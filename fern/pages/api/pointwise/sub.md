---
title: "sm.sub"
---

```lua
sm.sub(a, b)
sm.subtract(a, b)
Tensor:sub(b)
```

Elementwise difference `a - b`.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [sub_](/api/pointwise/sub-inplace) for the in-place form.


`sm.subtract` is an alias for `sm.sub`.
