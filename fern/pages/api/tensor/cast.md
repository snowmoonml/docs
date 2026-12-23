---
title: "sm.cast"
---

```lua
sm.cast(input, dtype)
Tensor:cast(dtype)
```

Converts floating-point and integer tensors to floating-point storage dtypes.

## Parameters

On CPU and CUDA, convert among `float16`, `bfloat16`, `float32`, and
`float64`, convert integer tensors (`int32`/`int64`) to any floating dtype,
and convert to or from `bool`. Floating-to-integer casts and integer-to-integer
casts are not supported by `cast`; use tensor creation or concatenation
casting with explicit `dtype` and `casting = "unsafe"` for checked conversions.

## Returns

A new tensor on the same device with the same shape. Floating-to-floating casts
pass the upstream gradient through in the source gradient dtype. Integer
sources and casts to `bool` or integer targets stop gradient tracking.
