---
title: "sm.optim.Adam"
---

```lua
sm.optim.Adam(parameters, options)
```

Creates Adam with bias-corrected first and second moments and coupled L2 weight decay.

## Parameters

`parameters` is a dense array of FP32/FP64 leaf tensors or [parameter groups](/api/optim/parameter-groups). A flat tensor list ignores duplicate entries. Defaults are `lr = 0.001`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, and `weight_decay = 0`. Weight decay is added to the gradient before updating the moments, unlike [`AdamW`](/api/optim/adamw).

## Returns

An [Optimizer](/api/optim/step). Each initialized parameter state holds `step`, `first`, and `second`, with the same named checkpoint integration as other optimizers.
