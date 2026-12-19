---
title: "sm.to"
---

```lua
sm.to(input, device)
Tensor:to(device)
```

Copies values to a contiguous tensor on the requested device.

## Parameters

`device` is `cpu` or `cuda`.

## Returns

A fresh contiguous Tensor with the same shape and dtype, including when the device is already the same. Backward transfers its gradient to the input device.
