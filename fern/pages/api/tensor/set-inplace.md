---
title: "Tensor:set_"
---

```lua
Tensor:set_(value, ...)
```

Writes one logical element and increments the shared storage version.

## Parameters

`value` must be representable in the tensor dtype. Provide one 1-based index per axis.

## Returns

The destination Tensor.

## Errors

Tracked writes require [sm.no_grad](/api/autograd/no-grad). Overlapping views reject writes.
