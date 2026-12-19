---
title: "sm.remat"
---

```lua
sm.remat(fn)
```

Wraps a region whose intermediates are recomputed during backward.

## Parameters

`fn` accepts tensors, scalar values, nil, and immutable random keys. It returns one floating-point tensor. Pass trainable tensors explicitly and use seeded or keyed random operations.

## Returns

An eager callable supporting first-order gradients.

## Errors

A tracked region rejects nested remat, in-place writes, mutable random draws, or captured tracked tensors. See [activation recomputation](/recomputation).
