---
title: "sm.autocast"
---

```lua
sm.autocast(dtype, fn, ...)
```

Sets the eager activation storage policy in a callback.

## Parameters

`dtype` is `float32` or `bfloat16`. BF16 mode requires CUDA compute capability 8.0 or higher.

## Returns

The callback's results. The previous policy is restored afterward.

## Notes

BF16 policy covers selected built-in operations, including eligible exact GELU and fused causal attention probabilities. See [precision](/cuda#choose-precision).
