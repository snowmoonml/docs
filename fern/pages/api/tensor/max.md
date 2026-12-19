---
title: "sm.max"
---

```lua
sm.max(input, axis, keepdim)
Tensor:max(axis, keepdim)
```

Reduces an axis or the entire input to maximum values.

## Parameters

`axis` and `keepdim` follow [sm.sum](/api/tensor/sum).

## Returns

A tensor of maximum values. In backward, ties divide the upstream gradient equally among the maxima.

Use [argmax](/api/tensor/argmax) to get the position of the first maximum.

## Errors

Raises if the reduction has no elements.
