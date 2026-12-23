---
title: "sm.where"
---

```lua
sm.where(mask, yes, no)
Tensor:where(yes, no)
```

Selects `yes` at nonzero mask positions and `no` elsewhere.

## Parameters

The mask may be a boolean tensor, a numeric tensor (`int32`/`int64`/`float32`/`float64`/`bfloat16`, where nonzero is true), or a Lua number. Numeric masks are normalized with an exact nonzero comparison before selection (including float64 subnormals and integer masks), while boolean masks are used directly. The alternatives may be float32/float64/bfloat16 tensors or Lua numbers; tensor devices must match and all shapes must broadcast.

## Returns

A new tensor with the broadcast shape and the alternatives' floating dtype. Gradients flow to the selected alternatives, with no gradient for the mask. Integer/floating mask normalization participates in `sm.jit` capture and preserves the existing backward rules.
