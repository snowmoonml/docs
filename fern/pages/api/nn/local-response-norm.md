---
title: "sm.nn.LocalResponseNorm"
---

```lua
sm.nn.local_response_norm(input, options)
sm.nn.LocalResponseNorm(size, options)
```

Applies channel-wise Local Response Normalization over the final axis:
`x / (k + alpha / size * sum(window(x^2)))^beta` with window offsets
`-floor(size/2) .. floor((size-1)/2)`. Function options require `size` and
accept `alpha` (default `1e-4`), `beta` (default `0.75`), and `k` (default `1`).
The module takes `size` plus `alpha`/`beta`/`k` options.
