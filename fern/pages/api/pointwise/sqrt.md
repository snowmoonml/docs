---
title: "sm.sqrt"
---

```lua
sm.sqrt(x)
Tensor:sqrt()
```

Square root.

## Parameters

`x` is an FP32 tensor or Lua number. Lua numbers are treated as FP32 scalars.

## Returns

A new FP32 tensor with the input shape. See [sqrt_](/api/pointwise/sqrt-inplace) for the in-place form.

## Notes

Negative values give NaN.
