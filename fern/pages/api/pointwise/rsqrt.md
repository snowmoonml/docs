---
title: "sm.rsqrt"
---

```lua
sm.rsqrt(input)
Tensor:rsqrt()
```

Computes the reciprocal square root, `1 / sqrt(x)`, elementwise. Gradients flow through both division and square root. Zero yields infinity and negative inputs yield NaN. Composed from registry operations, so it supports autograd and JIT tracing.
