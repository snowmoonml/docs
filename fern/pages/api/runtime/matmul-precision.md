---
title: "sm.matmul_precision"
---

```lua
sm.matmul_precision(dtype, fn, ...)
```

Sets the matrix arithmetic policy within a callback.

## Parameters

`dtype` is `float32` or `bfloat16`. BF16 mode requires CUDA compute capability 8.0 or higher.

## Returns

The callback's results. Eligible FP32 matrix products may use BF16 arithmetic with FP32 output. The previous setting is restored afterward.
