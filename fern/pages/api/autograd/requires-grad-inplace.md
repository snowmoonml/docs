---
title: "Tensor:requires_grad_"
---

```lua
Tensor:requires_grad_(enabled)
```

Enables or clears gradient tracking on a leaf.

## Parameters

`enabled` defaults to `true`. Set it to `false` to clear tracking.

## Returns

The same Tensor.

## Errors

A recorded operation result cannot become a leaf by calling this method. Integer tensors cannot track gradients.
