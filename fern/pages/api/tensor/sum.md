---
title: "sm.sum"
---

```lua
sm.sum(input, axis, keepdim)
Tensor:sum(axis, keepdim)
```

Sums the input values.

## Parameters

`axis` is a 1-based dimension. If omitted, reduce all dimensions. `keepdim` is optional and defaults to `false`.

## Returns

A tensor on the input device. A reduced axis disappears unless `keepdim` is true, in which case it has extent `1`. Reducing all axes without `keepdim` produces a scalar. A sum over an empty reduction returns zero.

Use [mean](/api/tensor/mean) to divide by the reduction length before storing the result.
