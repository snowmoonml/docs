---
title: "Median, kthvalue, quantile, and trapezoidal integration"
---

```lua
sm.median(input, axis, keepdim)
Tensor:median(axis, keepdim)
sm.kthvalue(input, k, axis, keepdim)
Tensor:kthvalue(k, axis, keepdim)
sm.quantile(input, q, options)
Tensor:quantile(q, options)
sm.trapezoid(input, options)
Tensor:trapezoid(options)
sm.cumulative_trapezoid(input, options)
Tensor:cumulative_trapezoid(options)
```

`median` returns the lower middle value and, when `axis` is provided, also its
first sorted index (int64). `kthvalue(input, k, ...)` selects the one-based
`k`-th smallest value along an axis or flattened input, returning values and
indices. Both support `keepdim`, BF16 inputs, and autograd.

`quantile(input, q, options)` computes an interpolated quantile over the
flattened tensor or along `options.axis`/`options.dim` (one-based, negative
axes accepted; the two names cannot be combined). `q` is a finite number in
`[0, 1]`, a nonempty dense Lua array of such numbers, or a nonempty
one-dimensional tensor; scalar `q` reduces the selected axis, while an array
prepends a quantile axis. Options accept boolean `keepdim` (default `false`) and
string `method`: `"linear"` (default), `"lower"`, `"higher"`, or `"midpoint"`.
Floating inputs are supported (BF16 computes in FP32 and casts back); empty
inputs and invalid options raise errors.

`trapezoid` integrates along `dim` (default last axis) using uniform spacing
`dx` (default `1`) or explicit 1D coordinates `x` of matching length, returning
a tensor with the integrated axis removed. `cumulative_trapezoid` returns
per-position cumulative integrals (length `n - 1`); passing `initial` prepends
that scalar, restoring the original length.
