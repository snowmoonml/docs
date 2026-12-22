---
title: "sm.take_along_axis"
---

```lua
sm.take_along_axis(input, axis, indices)
Tensor:take_along_axis(axis, indices)
```

Reads elements using indices after broadcasting the axes other than the indexed axis.

## Parameters

The index tensor has the same rank and device as the input and uses `int32` or `int64`. Off-axis extents must be equal or broadcastable.

## Returns

A tensor with the index extent on `axis` and the broadcast extents on the other axes.

## Errors

Values must be one-based positions within the input extent on `axis`.

## Example

With one index row, `gather` reads from the first input row. `take_along_axis` broadcasts that row of indices across both input rows.

```lua
local sm = require("snowmoon")
local input = sm.tensor({10, 20, 30, 40, 50, 60}, {2, 3})
local indices = sm.indices({3, 1}, {1, 2})
local gathered = input:gather(2, indices)
local taken = input:take_along_axis(2, indices)
print(table.concat(gathered:shape(), "x") .. " | " ..
    table.concat(gathered:reshape({2}):to_table(), ","))
print(table.concat(taken:shape(), "x") .. " | " ..
    table.concat(taken:reshape({4}):to_table(), ","))
```

```text
1x2 | 30,10
2x2 | 30,10,60,40
```

[Gather shape and gradient rules](/api/tensor/gather)
