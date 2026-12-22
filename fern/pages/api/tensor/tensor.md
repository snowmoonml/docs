---
title: "sm.tensor"
---

```lua
sm.tensor(values, shape, options)
```

Creates a contiguous tensor from a dense, flat Lua array in row-major order.
To initialize every element to the same value, use [`sm.full`](/api/tensor/full).

## Parameters

- `values` — numeric array, or an array of booleans for `bool` storage. An `int64` tensor also accepts exact LuaJIT `int64_t` values.
- `shape` — optional table of nonnegative integer extents. Defaults to `{#values}`. Use `{}` for a scalar.
- `options` — optional table with `dtype` (default `float32`), `device` (default `cpu`), and `requires_grad` (default `false`).

## Returns

A Tensor of the requested shape. Storage dtypes include `float16`, `bfloat16`,
`float32`, `float64`, `int32`, `int64`, and `bool`. Check the operator and
[device support](/support) for narrower dtype limits.

## Errors

The number of values must equal the product of the extents. Integer and boolean tensors cannot require gradients.

## Example

```lua
local sm = require("snowmoon")
local t = sm.tensor({1, 2, 3, 4}, {2, 2})
print(t:get(2, 1)) -- 3
```
