---
title: "sm.optim.Adamax"
---

```lua
sm.optim.Adamax(parameters, options)
```

Creates Adamax, which tracks a first-moment average and an exponentially
weighted infinity norm of the gradient. The infinity-norm accumulator is
`inf_t = max(beta2 * inf_{t-1}, |g_t| + eps)`, and the update uses
`lr / (1 - beta1^t)` bias correction divided by `inf_t`.

## Parameters

`parameters` is a dense array of FP32/FP64 leaf tensors or
[parameter groups](/api/optim/parameter-groups). A flat tensor list ignores
duplicate entries.

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `0.002` | Learning rate. |
| `beta1` | `0.9` | First-moment decay, in `[0, 1)`. |
| `beta2` | `0.999` | Infinity-norm decay, in `[0, 1)`. |
| `eps` | `1e-8` | Added to `|gradient|` before updating the infinity norm. |
| `weight_decay` | `0` | Adds `weight_decay * parameter` to the gradient before moments, matching PyTorch Adamax. |
| `maximize` | `false` | Reverse the objective gradient before adding any weight decay. |

## Returns

An [Optimizer](/api/optim/step). Each initialized parameter state holds
`step`, `first`, and `inf`, with named checkpoint integration and
`step_with_grads` support.
