---
title: "sm.cast"
---

```lua
sm.cast(input, dtype)
Tensor:cast(dtype)
```

Converts a floating-point tensor to a floating-point storage dtype.

## Parameters

On CPU and CUDA, convert among `float16`, `bfloat16`, `float32`, and
`float64`, or convert to or from `bool`. Integer conversions through this
operator require `bool` as one endpoint.

## Returns

A new tensor on the same device with the same shape. For floating casts,
backward passes the upstream gradient through in the source gradient dtype.
Casts to `bool` stop gradient tracking.
