---
title: "sm.eq"
---

```lua
sm.eq(a, b)
Tensor:eq(b)
sm.gt(a, b)
Tensor:gt(b)
sm.ge(a, b)
Tensor:ge(b)
sm.ne(a, b)
Tensor:ne(b)
```

Elementwise comparisons.

## Parameters

`a` and `b` are FP32 tensors or Lua numbers. Tensor operands share a device. Shapes must broadcast from the trailing axes.

## Returns

An FP32 tensor of 0 and 1 values. `eq` and `ne` test equality and inequality; `gt` and `ge` are the strict and non-strict greater-than relations. `ne(NaN, NaN)` is 1 while `gt`, `ge`, `lt`, and `le` are 0 for unordered inputs. Comparison outputs carry no gradient to their inputs.
