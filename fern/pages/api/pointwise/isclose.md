---
title: "sm.isclose"
---

```lua
sm.isclose(input, other, options)
Tensor:isclose(other, options)
```

Returns a boolean tensor for elementwise `abs(input - other) <= atol +
rtol * abs(other)`. Options accept finite non-negative `rtol` (default `1e-5`),
`atol` (default `1e-8`), and boolean `equal_nan` (default `false`). Supports
broadcasted float32/float64/BF16 operands.
