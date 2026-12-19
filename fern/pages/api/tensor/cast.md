---
title: "sm.cast"
---

```lua
sm.cast(input, dtype)
Tensor:cast(dtype)
```

Converts a floating-point tensor to a floating-point storage dtype.

## Parameters

`dtype` must be `float32` or `bfloat16`. This operation accepts floating-point tensors.

## Returns

A new tensor on the same device with the same shape. Backward passes the upstream FP32 gradient through.
