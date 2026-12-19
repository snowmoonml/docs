---
title: "sm.maximum"
---

```lua
sm.maximum(a, b)
Tensor:maximum(b)
```

Elementwise maximum.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [maximum_](/api/pointwise/maximum-inplace) for the in-place form.

## Notes

On ties, each input receives half the upstream gradient.
