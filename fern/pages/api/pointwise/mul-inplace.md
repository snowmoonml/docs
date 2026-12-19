---
title: "sm.mul_"
---

```lua
sm.mul_(destination, operand)
Tensor:mul_(operand)
```

Applies [mul](/api/pointwise/mul) and writes the result into the destination.

## Parameters

`destination` is a writable FP32 tensor. `operand` is a number or FP32 tensor broadcastable to the destination.

## Returns

The destination Tensor with its storage version incremented.

## Errors

Raises if output shape would change, if destination elements overlap, or if a tracked input is used while recording gradients.
