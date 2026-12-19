---
title: "sm.stack"
---

```lua
sm.stack(tensors, axis, options)
sm.stack(tensors, options)
```

Joins a nonempty list of equally shaped tensors along a new axis. The axis is 1-based and defaults to `1`. For inputs with rank `r`, choose an axis from `1` through `r + 1`.

## Parameters

- `tensors` is a dense list of tensors with the same shape and device. Inputs may be transposed or sliced views.
- `axis` is the position of the new axis in the result.
- `options` accepts the same `dtype` and `casting` settings as [`sm.concat`](/api/tensor/concat). Dtypes promote automatically by default. Pass `{ casting = "safe" }` to require a lossless conversion.

## Returns

A contiguous tensor with independent storage. The new axis has one element per input tensor. Floating outputs support backpropagation to the floating inputs.

## Example

```lua
local sm = require("snowmoon")
local a = sm.tensor({1, 2, 3})
local b = sm.tensor({4, 5, 6})
local rows = sm.stack({a, b})         -- shape {2, 3}
local columns = sm.stack({a, b}, 2)  -- shape {3, 2}
print(rows:get(1, 2), columns:get(1, 2)) -- 2  4
```
