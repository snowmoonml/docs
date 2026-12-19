---
title: "sm.optim.AdamW"
---

```lua
sm.optim.AdamW(parameters, options)
```

Creates Adam with decoupled weight decay and bias-corrected first and second moments.

## Parameters

`parameters` is a dense array of FP32 leaf tensors or of [parameter groups](/api/optim/parameter-groups). A flat tensor list ignores duplicate entries. Defaults are `lr = 0.001`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, and `weight_decay = 0.01`.

## Returns

An [Optimizer](/api/optim/step). The per-parameter state holds `step`, `first` and `second` after updates.
