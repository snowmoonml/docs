---
title: "Tensor:copy_"
---

```lua
Tensor:copy_(source)
```

Copies source values into an existing tensor.

## Parameters

The source must have the same shape and dtype. Devices may differ. Aliased source storage is snapshotted for the copy.

## Returns

The destination Tensor. Its storage version increases.

## Errors

Raises for a shape or dtype mismatch, an overlapping destination, or tracked writes outside `sm.no_grad`.
