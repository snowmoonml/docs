---
title: "sm.var"
---

```lua
sm.var(input, axis, keepdim, correction)
sm.var_mean(input, axis, keepdim, correction)
Tensor:var_mean(axis, keepdim, correction)
Tensor:var(axis, keepdim, correction)
```

Computes the sum of squared deviations from the mean divided by `N - correction`, where `N` is the number of elements in the reduction.

## Parameters

- `input` is a `float32` or `bfloat16` tensor.
- `axis` is a 1-based dimension. Omit it to reduce the entire tensor.
- `keepdim` defaults to `false`. Set it to `true` to keep each reduced dimension at size 1.
- `correction` is a finite number and defaults to `0`. Use `1` for the corrected sample variance or to match the default of `torch.var`.

## Returns

A tensor on the input device with the same dtype as the input. Statistics are accumulated in double precision. Empty slices, slices containing NaN, and slices with `N - correction <= 0` return NaN. Gradients are FP32.

For the square root of variance, use [`sm.std`](/api/tensor/std).

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({ 1, 3 })
print(x:var():get())                  -- 1
print(x:var(nil, false, 1):get())     -- 2
```


`var_mean` returns `(variance, mean)` using the same arguments.
