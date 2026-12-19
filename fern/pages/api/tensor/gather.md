---
title: "sm.gather"
---

```lua
sm.gather(input, axis, indices)
Tensor:gather(axis, indices)
```

Reads elements from one axis using one-based indices.

## Parameters

`indices` must be `int32` or `int64` on the input device and have the same rank as `input`. Off the selected axis its extents cannot exceed the input extents. `axis` is 1-based.

## Returns

A new tensor shaped like `indices` with the dtype and device of `input`. Repeated reads add their gradient contributions to the same source position.

## Errors

An index outside `1..input:shape()[axis]` raises an error. CUDA gradient accumulation can vary in floating-point addition order.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({10, 20, 30})
local y = x:gather(1, sm.indices({3, 1, 3}))
print(y:get(1), y:get(2), y:get(3)) -- 30 10 30
```
