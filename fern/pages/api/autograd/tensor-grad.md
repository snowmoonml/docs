---
title: "Tensor.grad"
---

```lua
Tensor.grad
```

Accumulated leaf gradient for the current training loop. FP64 leaves use
FP64 gradients. FP32, FP16, and BF16 leaves use FP32 gradients.

## Value

A Tensor with matching shape and device, or `nil` before a gradient is published or after it is cleared.
