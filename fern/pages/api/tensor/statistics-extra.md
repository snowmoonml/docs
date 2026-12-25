---
title: "Median, kthvalue, and trapezoidal integration"
---

```lua
sm.median(input, axis, keepdim)
Tensor:median(axis, keepdim)
sm.kthvalue(input, k, axis, keepdim)
Tensor:kthvalue(k, axis, keepdim)
sm.trapezoid(input, options)
Tensor:trapezoid(options)
sm.cumulative_trapezoid(input, options)
Tensor:cumulative_trapezoid(options)
```

`median` returns the lower middle value and, when `axis` is provided, also its
first sorted index (int64). `kthvalue(input, k, ...)` selects the one-based
`k`-th smallest value along an axis or flattened input, returning values and
indices. Both support `keepdim`, BF16 inputs, and autograd.

`trapezoid` integrates along `dim` (default last axis) using uniform spacing
`dx` (default `1`) or explicit 1D coordinates `x` of matching length, returning
a tensor with the integrated axis removed. `cumulative_trapezoid` returns
per-position cumulative integrals (length `n - 1`); passing `initial` prepends
that scalar, restoring the original length.
