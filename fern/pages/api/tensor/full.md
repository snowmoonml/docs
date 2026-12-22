---
title: "sm.full"
---

```lua
sm.full(shape, value, options)
sm.ones_like(input, options)
sm.full_like(input, value, options)
sm.rand_like(input, source, options)
sm.randn_like(input, source, options)
```

Creates a contiguous tensor with every element set to `value`.

`zeros_like`, `ones_like`, and `full_like` preserve the input shape and copy
its device and dtype unless `options` overrides them. `options` accepts
`dtype`, `device`, and `requires_grad`. `rand_like` and `randn_like` require
an explicit generator or key, sample in float32, and cast to the requested
floating dtype. They reproduce the same values from the same generator state
or key. Integer inputs require an explicit floating `dtype` for random or
fill values with `requires_grad`.

## Parameters

- `shape` — table of nonnegative integer extents. Use `{}` for a scalar. A zero extent gives an empty tensor.
- `value` — Lua number. With `dtype = "int64"`, a signed LuaJIT `int64_t` value such as `9007199254740993LL` is also accepted.
- `options` — optional table with `dtype` (default `float32`), `device` (default `cpu`), and `requires_grad` (default `false`).

## Returns

A Tensor with the requested shape and dtype. Supported dtypes are `float32`, `bfloat16`, `int32`, and `int64`. The default dtype is `float32` for both whole and fractional fill values.

## Errors

Integer dtypes require an exact integer value within range. Integer tensors cannot require gradients. Like [`sm.tensor`](/api/tensor/tensor), `sm.full` is an eager constructor. Create tensors outside the function passed to `sm.jit`.

## Example

```lua
local sm = require("snowmoon")
local weights = sm.full({2, 3}, 0.25, { requires_grad = true })
local ids = sm.full({3}, 1, { dtype = "int64" })
print(weights:get(2, 3), ids:dtype()) -- 0.25, int64
```
