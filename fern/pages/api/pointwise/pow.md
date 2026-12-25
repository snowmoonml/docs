---
title: "sm.pow"
---

```lua
sm.pow(a, b)
sm.power(a, b)
Tensor:pow(b)
```

Elementwise exponentiation `a ^ b`.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

A new FP32 tensor with the broadcast shape. See [pow_](/api/pointwise/pow-inplace) for the in-place form.

## Notes

Fractional powers of negative bases can produce NaN.
