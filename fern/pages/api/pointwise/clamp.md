---
title: "sm.clamp and sm.clip"
---

```lua
sm.clamp(input, minimum, maximum)
Tensor:clamp(minimum, maximum)
sm.clip(input, minimum, maximum)
Tensor:clip(minimum, maximum)
```

Limits values to an optional lower and upper bound.

## Parameters

`input` is a floating tensor. `minimum` and `maximum` are numbers or broadcastable tensors; pass `nil` to omit one bound, but at least one bound is required. Numeric bounds must satisfy `minimum <= maximum` and must not be NaN. `clip` is an alias of `clamp`.

## Returns

A tensor with the broadcast input/bound shape and the input dtype and device. NaNs in the input propagate. Numeric bounds saturate at or beyond the bound and give zero input gradient at the exact boundary; tensor bounds use maximum/minimum semantics and split gradients on ties. Composed from registry operations, so it works with autograd and `sm.jit`.
