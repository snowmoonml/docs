---
title: "sm.arange"
---

```lua
sm.arange(stop, options)
sm.arange(start, stop, options)
sm.arange(start, stop, step, options)
sm.linspace(start, stop, steps, options)
```

Creates a one-dimensional tensor starting at `start` and moving by `step` up to the exclusive bound `stop`. Supply a negative step for a descending range. A range that cannot advance toward its bound is empty.

## Parameters

- `start` — first value. Defaults to `0` when only `stop` is supplied.
- `stop` — exclusive end of the range.
- `step` — nonzero increment. Defaults to `1`.
- `options` — optional table with `dtype` (default `int64`) and `device` (default `cpu`).

## Returns

A contiguous Tensor. Supported dtypes are `int64`, `int32`, `float32`, and `bfloat16`. The tensor starts with gradient tracking disabled. Like [`sm.tensor`](/api/tensor/tensor), this is an eager constructor.

Integer ranges require exact integer arguments. Use signed LuaJIT `LL` literals for large inputs. An `int32` range raises an error if a generated value falls outside that dtype.

Fractional ranges require an explicit floating dtype and finite Lua-number arguments. The bounds are evaluated in Lua's numeric precision before writing elements to the output dtype. Rounding to the output dtype can produce repeated values or a stored value equal to the bound.

`sm.linspace(start, stop, steps, options)` returns `steps` evenly spaced
values with both endpoints included. `steps` defaults to `100` and must be a
non-negative integer; zero steps return an empty tensor and one step returns
`start`. `start` and `stop` must be finite numbers. The output dtype must be
floating and defaults to `float32`. Pass `{ dtype = "float64", requires_grad = true, device = "cpu" }`
as the final argument, or as the third argument when `steps` is omitted.

## Example

```lua
local sm = require("snowmoon")
local ids = sm.arange(1, 5, { dtype = "int32" })
print(ids:get(1), ids:get(4)) -- 1, 4

local fractions = sm.arange(0, 1, 0.25, { dtype = "float32" })
print(fractions:get(4)) -- 0.75
```
