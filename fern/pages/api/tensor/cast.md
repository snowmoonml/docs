---
title: "sm.cast"
---

```lua
sm.cast(input, dtype)
Tensor:cast(dtype)
```

Converts tensors among all supported numeric and boolean storage dtypes.

## Parameters

On CPU and CUDA, `cast` supports:
- floating-to-floating conversions among `float16`, `bfloat16`, `float32`,
  and `float64`;
- integer-to-floating conversions (`int32`/`int64` to any floating dtype);
- integer-to-integer conversions (`int32`/`int64`), checking destination range;
- floating-to-integer conversions (`float16`, `bfloat16`, `float32`,
  `float64` to `int32`/`int64`), truncating toward zero and checking that the
  value lies within the destination range;
- conversions to or from `bool` (nonzero semantics for numeric-to-bool).

Out-of-range values, infinities, and `NaN` targeting integer dtypes fail with
`cast value out of range for <dtype>`; conversion failures do not mutate the
source tensor. NumPy 2.5.4 reference values are recorded in
`tests/fixtures/integer_casts.lua`.

## Returns

A new tensor on the same device with the same shape. Floating-to-floating casts
pass the upstream gradient through in the source gradient dtype. Integer
sources and casts to `bool` or integer targets stop gradient tracking.
