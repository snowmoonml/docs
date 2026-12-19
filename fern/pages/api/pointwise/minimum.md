---
title: "sm.minimum"
---

```lua
sm.minimum(a, b)
Tensor:minimum(b)
```

Elementwise minimum.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [minimum_](/api/pointwise/minimum-inplace) for the in-place form.

## Notes

On ties, each input receives half the upstream gradient.
