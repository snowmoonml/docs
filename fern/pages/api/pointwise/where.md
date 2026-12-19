---
title: "sm.where"
---

```lua
sm.where(mask, yes, no)
Tensor:where(yes, no)
```

Selects `yes` at nonzero mask positions and `no` elsewhere.

## Parameters

The mask and alternatives are FP32 tensors or Lua numbers. Tensor devices must match and their shapes must broadcast.

## Returns

A new FP32 tensor with the broadcast shape. Gradients flow to the selected alternatives, with no gradient for the mask.
