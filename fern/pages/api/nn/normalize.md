---
title: "sm.nn.Normalize"
---

```lua
sm.nn.Normalize(options)
sm.nn.normalize(input, options)
sm.normalize(input, options)
Tensor:normalize(options)
```

Normalizes a tensor along a selected axis by its Lp norm. Options accept `axis`
(one-based or negative, default final axis), `p` (default `2`, positive or
`math.huge`), and non-negative finite `epsilon` (default `1e-12`) used to clamp
the denominator. Supports float32, float64, and bfloat16 with autograd.
