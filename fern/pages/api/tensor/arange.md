---
title: "sm.arange"
---

```lua
sm.arange(stop, options)
sm.arange(start, stop, options)
sm.arange(start, stop, step, options)
```

Creates a one-dimensional tensor starting at `start` and moving by `step` up to the exclusive bound `stop`. Supply a negative step for a descending range. A range that cannot advance toward its bound is empty.

## Parameters

- `start` — first value. Defaults to `0` when only `stop` is supplied.
- `stop` — exclusive end of the range.
- `step` — nonzero increment. Defaults to `1`.
- `options` — optional table with `dtype` (default `int64`), `device` (default `cpu`), and boolean `requires_grad` (default `false`).

## Returns

A contiguous Tensor. Supported dtypes are `int64`, `int32`, `float32`, `float64`, `float16`, and `bfloat16`. The tensor starts with gradient tracking disabled unless `requires_grad = true` is requested with a floating-point dtype; such a result is a leaf tensor that can receive gradients. Requesting `requires_grad` with an integer dtype raises an error. Like [`sm.tensor`](/api/tensor/tensor), this is an eager constructor.

Integer ranges require exact integer arguments. Use signed LuaJIT `LL` literals for large inputs. An `int32` range raises an error if a generated value falls outside that dtype.

Fractional ranges require an explicit floating dtype and finite Lua-number arguments. The bounds are evaluated in Lua's numeric precision before writing elements to the output dtype. Rounding to the output dtype can produce repeated values or a stored value equal to the bound.

## Example

```lua
local sm = require("snowmoon")
local ids = sm.arange(1, 5, { dtype = "int32" })
print(ids:get(1), ids:get(4)) -- 1, 4

local fractions = sm.arange(0, 1, 0.25, { dtype = "float32" })
print(fractions:get(4)) -- 0.75
```
