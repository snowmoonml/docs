---
title: "sm.rand"
---

```lua
sm.rand(shape, source, options)
```

Samples uniform values on `[0, 1)`.

## Parameters

`shape` is a table of extents. `source` is an explicit Generator or RandomKey. Optional `options.device` defaults to CPU. `options.dtype` only accepts `float32`.

## Returns

A contiguous FP32 Tensor. Generator draws advance by one Philox block per four values, rounded up. Empty draws do not advance.
