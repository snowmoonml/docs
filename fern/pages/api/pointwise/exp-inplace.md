---
title: "sm.exp_"
---

```lua
sm.exp_(destination)
Tensor:exp_()
```

Applies [exp](/api/pointwise/exp) and writes the result into the destination.

## Parameters

`destination` is a writable FP32 tensor.

## Returns

The destination Tensor with its storage version incremented.

## Errors

Raises if output shape would change, if destination elements overlap, or if a tracked input is used while recording gradients.
