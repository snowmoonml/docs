---
title: "sm.diff"
---

```lua
sm.diff(input, options)
Tensor:diff(options)
```

Computes finite differences along `axis` (default final axis, supporting
negative axes) with optional positive integer order `n` (default `1`).
Non-positive resulting extents produce empty tensors; supports autograd and
dtype preservation including BF16 promotion fallback.
