---
title: "sm.abs"
---

```lua
sm.abs(x)
sm.absolute(x)
Tensor:abs()
```

Absolute value.

## Parameters

`x` is an FP32 tensor or Lua number. Lua numbers are treated as FP32 scalars.

## Returns

A new FP32 tensor with the input shape. See [abs_](/api/pointwise/abs-inplace) for the in-place form.

## Notes

The gradient is zero at zero.
