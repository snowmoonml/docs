---
title: "sm.custom_gradient"
---

```lua
sm.custom_gradient(forward, backward)
```

Wraps an eager function with a user-supplied derivative.

## Parameters

`forward(...)` returns a floating tensor with fresh storage plus an optional flat table of saved values. `backward(saved, dy)` returns one FP32 tensor or explicit `nil` per forward argument.

## Returns

An eager callable that uses the supplied derivative. See [Extend autograd](/custom-ops) for a complete example.

## Errors

Raises for aliased output storage, mismatched gradient shape or device, or modified saved tensors.
