---
title: "sm.optim.Adadelta"
---

```lua
sm.optim.Adadelta(parameters, options)
```

Creates Adadelta, which substitutes exponentially weighted squared gradients and
squared parameter updates for a global learning-rate denominator. The update
uses the previous accumulated update before updating it with the new squared
step.

## Parameters

`parameters` is a dense array of FP32/FP64 leaf tensors or
[parameter groups](/api/optim/parameter-groups). A flat tensor list ignores
duplicate entries.

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `1.0` | Learning rate multiplier. |
| `rho` | `0.9` | Decay for squared gradients and updates, in `[0, 1]`. |
| `eps` | `1e-6` | Positive stabilizer inside both square roots. |
| `weight_decay` | `0` | Adds `weight_decay * parameter` to the gradient before accumulation. |
| `maximize` | `false` | Reverse the objective gradient before adding any weight decay. |

## Returns

An [Optimizer](/api/optim/step). Each initialized parameter state holds
`step`, `square_avg`, and `acc_delta`, with checkpoint restore and
`step_with_grads` support.
