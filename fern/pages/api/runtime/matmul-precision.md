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

## Eligibility and fallback

The fast FP32-input path requires a cuBLAS-compatible layout, matrix dimensions divisible by 8, and operand offsets, leading dimensions, and active batch strides divisible by 4 elements. An ineligible FP32 product uses ordinary FP32 arithmetic. For example, a contiguous `{8, 8} × {8, 8}` product can use the fast path. Changing the left operand to `{7, 8}` uses the FP32 path. Both return FP32.

Explicit BF16 tensors can also be multiplied outside this scope. They use BF16 storage and produce FP32 output. The CUDA backend can use its own kernel when the device or layout precludes BF16 cuBLAS dispatch. [Matmul input and output rules](/api/tensor/matmul)
