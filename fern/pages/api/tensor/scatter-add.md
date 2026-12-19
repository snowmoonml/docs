---
title: "sm.scatter_add"
---

```lua
sm.scatter_add(input, axis, indices, source)
Tensor:scatter_add(axis, indices, source)
```

Copies the input and adds each source value to its indexed destination.

## Parameters

Uses the shape, index, and device rules of [scatter](/api/tensor/scatter). Input and source use matching FP32 or BF16 storage.

## Returns

A tensor with the shape and dtype of `input`. Repeated destinations sum. BF16 inputs accumulate in FP32 before conversion back to BF16.

## Notes

CUDA can use atomic additions. Their floating-point accumulation order can vary.
