---
title: "sm.log_"
---

```lua
sm.log_(destination)
Tensor:log_()
```

Applies [log](/api/pointwise/log) and writes the result into the destination.

## Parameters

`destination` is a writable FP32 tensor.

## Returns

The destination Tensor with its storage version incremented.

## Errors

Raises if output shape would change, if destination elements overlap, or if a tracked input is used while recording gradients.
