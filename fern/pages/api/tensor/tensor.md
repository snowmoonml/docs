---
title: "sm.tensor"
---

```lua
sm.tensor(values, shape, options)
```

Creates a contiguous tensor from a dense, flat Lua array in row-major order.
To initialize every element to the same value, use [`sm.full`](/api/tensor/full).

## Parameters

- `values` — numeric array. An `int64` tensor also accepts exact LuaJIT `int64_t` values.
- `shape` — optional table of nonnegative integer extents. Defaults to `{#values}`. Use `{}` for a scalar.
- `options` — optional table with `dtype` (default `float32`), `device` (default `cpu`), and `requires_grad` (default `false`).

## Returns

A Tensor of the requested shape. Supported dtypes are `float32`, `bfloat16`, `int32`, and `int64`.

## Errors

The number of values must equal the product of the extents. Integer tensors cannot require gradients.

## Example

```lua
local sm = require("snowmoon")
local t = sm.tensor({1, 2, 3, 4}, {2, 2})
print(t:get(2, 1)) -- 3
```
