---
title: "sm.std"
---

```lua
sm.std(input, axis, keepdim, correction)
sm.std_mean(input, axis, keepdim, correction)
Tensor:std_mean(axis, keepdim, correction)
Tensor:std(axis, keepdim, correction)
```

Computes the square root of the variance in double precision before storing the result. It accepts the same arguments and uses the same `correction = 0` default as [`sm.var`](/api/tensor/var). Pass `1` to match the default of `torch.std`.

## Returns

A tensor on the input device with the same floating-point dtype as the input. Empty slices and slices with `N - correction <= 0` return NaN. Gradients are FP32. For a valid constant slice, backward returns zero gradients.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({ 1, 3, 2, 6 }, { 2, 2 })
local rows = x:std(2)
print(rows:get(1), rows:get(2)) -- 1  2
```


`std_mean` returns `(std, mean)` using the same arguments.
