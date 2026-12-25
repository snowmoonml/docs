---
title: "sm.clamp and sm.clip"
---

```lua
sm.clamp(input, minimum, maximum)
Tensor:clamp(minimum, maximum)
sm.clip(input, minimum, maximum)
sm.clamp_min(input, minimum)
sm.clamp_max(input, maximum)
sm.clip_min(input, minimum)
sm.clip_max(input, maximum)
Tensor:clamp_min(minimum)
Tensor:clamp_max(maximum)
Tensor:clip_min(minimum)
Tensor:clip_max(maximum)
Tensor:clip(minimum, maximum)
```

Limits values to an optional lower and upper bound.

## Parameters

`input` is a floating tensor. `minimum` and `maximum` are numbers or broadcastable tensors; pass `nil` to omit one bound, but at least one bound is required. Numeric bounds must satisfy `minimum <= maximum` and must not be NaN. `clip` is an alias of `clamp`; `clamp_min`/`clamp_max` and
`clip_min`/`clip_max` require the corresponding single bound.

## Returns

A tensor with the broadcast input/bound shape and the input dtype and device. NaNs in the input propagate. Numeric bounds saturate at or beyond the bound and give zero input gradient at the exact boundary; tensor bounds use maximum/minimum semantics and split gradients on ties. Composed from registry operations, so it works with autograd and `sm.jit`.
