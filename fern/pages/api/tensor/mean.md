---
title: "sm.mean"
---

```lua
sm.mean(input, axis, keepdim, dtype)
Tensor:mean(axis, keepdim, dtype)
```

Computes the arithmetic mean over one axis or over the entire tensor. The sum is accumulated in higher precision and divided before the result is stored.

Use [`sm.var`](/api/tensor/var) or [`sm.std`](/api/tensor/std) to measure spread around the mean.

## Parameters

- `input` is a tensor. Integer inputs require an explicit floating-point `dtype`.
- `axis` is a 1-based dimension. Omit it to reduce the entire tensor.
- `keepdim` defaults to `false`. Set it to `true` to keep every reduced axis at size 1.
- `dtype` is `"float32"` or `"bfloat16"`. When supplied, values are converted to this dtype before averaging. A floating-point input keeps its dtype by default.

## Returns

A new tensor on the input device. A reduction with no elements returns NaN. A NaN in the input propagates to its slice's mean. Backward divides the upstream FP32 gradient by the reduction length and broadcasts it back over the reduced dimension.

## Errors

Raises for an invalid axis or output dtype, or for an integer input without an explicit output dtype.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4}, {2, 2})
local rows = x:mean(2)
print(rows:get(1), rows:get(2)) -- 1.5  3.5
print(sm.indices({1, 2}):mean(nil, false, "float32"):get()) -- 1.5
```
