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
