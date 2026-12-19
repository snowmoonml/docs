---
title: "sm.scatter"
---

```lua
sm.scatter(input, axis, indices, source)
Tensor:scatter(axis, indices, source)
```

Copies the input and replaces indexed elements with source values.

## Parameters

`indices` and `source` must have identical shapes. Both align with `input` by the rank, bounds, and off-axis extent rules of [gather](/api/tensor/gather). `source` shares the input's dtype and device.

## Returns

A new tensor with the shape of `input`.

## Errors

Out-of-range indices or duplicate output destinations raise errors.
