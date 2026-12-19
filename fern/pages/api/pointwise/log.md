---
title: "sm.log"
---

```lua
sm.log(x)
Tensor:log()
```

Natural logarithm.

## Parameters

`x` is an FP32 tensor or Lua number. Lua numbers are treated as FP32 scalars.

## Returns

A new FP32 tensor with the input shape. See [log_](/api/pointwise/log-inplace) for the in-place form.

## Notes

Zero gives negative infinity and negative values give NaN.
