---
title: "sm.gt"
---

```lua
sm.gt(a, b)
sm.greater(a, b)
Tensor:gt(b)
```

Elementwise strict greater-than comparison.

## Parameters

`a` and `b` are floating, integer, or boolean tensors or Lua scalars. Tensor operands share a device. Shapes broadcast from trailing axes. Integer and boolean operands are compared in float64 on CPU/CUDA (float32 on Metal/ROCm); int64 values beyond 2^53 lose precision in that conversion.

## Returns

A floating mask tensor of 0 and 1 values (same floating dtype as the operands, or float64/float32 after integer/boolean conversion). Unordered inputs such as NaN yield 0. Comparison outputs carry no gradient to their inputs.


`sm.greater` is an alias for `sm.gt`.
