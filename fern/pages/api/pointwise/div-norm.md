---
title: "Floor/trunc division, norm, and NaN reductions"
---

```lua
sm.floor_divide(input, divisor)
Tensor:floor_divide(divisor)
sm.trunc_divide(input, divisor)
Tensor:trunc_divide(divisor)
sm.norm(input, options)
Tensor:norm(options)
sm.nanprod(input, axis, keepdim)
Tensor:nanprod(axis, keepdim)
sm.nanargmax(input, axis, keepdim)
Tensor:nanargmax(axis, keepdim)
```

`floor_divide` and `trunc_divide` divide floating tensors by a scalar or
same-dtype/same-device tensor, then round the quotient down or toward zero with
BF16 promotion/rounding. `norm` forwards to `sm.linalg.vector_norm` with
`ord`, `axis`, and `keepdim` options. `nanprod` treats NaN as `1` before
multiplying; `nanargmax` replaces NaNs with `-inf` before selecting the first
maximum (all-NaN slices therefore select index `1`).
