---
title: "sm.neg"
---

```lua
sm.neg(x)
sm.negative(x)
Tensor:neg()
```

Arithmetic negation.

## Parameters

`x` is an FP32 tensor or Lua number. Lua numbers are treated as FP32 scalars.

## Returns

A new FP32 tensor with the input shape. See [neg_](/api/pointwise/neg-inplace) for the in-place form.
