---
title: "Tensor.grad"
---

```lua
Tensor.grad
```

Accumulated FP32 leaf gradient for the current training loop.

## Value

A Tensor with matching shape and device, or `nil` before a gradient is published or after it is cleared.
