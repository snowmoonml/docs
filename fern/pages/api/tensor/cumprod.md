---
title: "sm.cumprod"
---

```lua
sm.cumprod(input, axis)
sm.cummax(input, axis)
sm.cummin(input, axis)
Tensor:cummax(axis)
Tensor:cummin(axis)
sm.logcumsumexp(input, axis)
Tensor:logcumsumexp(axis)
Tensor:cumprod(axis)
```

Computes inclusive cumulative products along `axis` (default final axis,
negative axes supported). Supports autograd and BF16 promotion fallback.


`logcumsumexp(input, axis)` computes inclusive log-sum-exp cumulative values
along the axis (default final axis, negative axes supported).


`cummax` and `cummin` return `(values, indices)` along `axis` (default final
axis, negative axes supported). Ties retain the earliest index; indices are
int64. BF16 inputs promote to FP32 for comparisons and round values back. Both
support autograd, JIT, and `vmap`; explicit ONNX export is covered by the
deterministic serialization tests.
