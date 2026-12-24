---
title: "sm.custom_gradient"
---

```lua
sm.custom_gradient(forward, backward, jvp)
```

Wraps an eager function with a user-supplied derivative.

## Parameters

`forward(...)` returns a floating tensor with fresh storage plus an optional flat table of saved values. `backward(saved, dy)` returns one FP32 tensor or explicit `nil` per forward argument. The optional `jvp(saved, output, tangent1, ..., tangentN)` returns one tangent tensor matching the output's shape, dtype, and device; pass `nil` for forward arguments without an active tangent. Saved values, outputs, and input tangents are write-protected inside the rule, the rule receives a shallow copy of the saved table, and rules written with Snowmoon operations preserve the active reverse tape for outer differentiation. Backward callbacks written with Snowmoon operations also support higher-order reverse and forward-over-reverse differentiation.

## Returns

An eager callable that uses the supplied derivative. See [Extend autograd](/custom-ops) for a complete example.

## Errors

Raises for aliased output storage, mismatched gradient or tangent shape or device, a missing `jvp` rule when an active tangent reaches the call, modified saved tensors, or writes to protected inputs inside a rule.
