---
title: "sm.nn.dropout"
---

```lua
sm.nn.dropout(input, probability, seed)
```

Zeros selected elements and scales survivors by `1 / (1 - probability)`.

## Parameters

`probability` is in `[0, 1)`. `seed` is a required unsigned 32-bit integer. The same input shape and seed reproduce the mask. Call dropout where the training loop needs it.

## Returns

A Tensor with the input shape. Backward reuses the forward mask.
