---
title: "sm.optim.NAdam"
---

```lua
sm.optim.NAdam(parameters, options)
```

Creates Nesterov Adam (Dozat's NAdam with PyTorch's momentum schedule). The
first and second moments are updated with `beta1` and `beta2`, while the
Nesterov mixing uses a running product of scheduled `mu` coefficients controlled
by `momentum_decay`.

## Parameters

`parameters` is a dense array of FP32/FP64 leaf tensors or
[parameter groups](/api/optim/parameter-groups). A flat tensor list ignores
duplicate entries.

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `0.002` | Learning rate. |
| `beta1` | `0.9` | First-moment decay, in `[0, 1)`. |
| `beta2` | `0.999` | Second-moment decay, in `[0, 1)`. |
| `eps` | `1e-8` | Positive denominator stabilizer added after the corrected RMS. |
| `weight_decay` | `0` | Coupled L2 penalty added to the gradient, or decoupled decay when `decoupled_weight_decay = true`. |
| `momentum_decay` | `0.004` | Positive momentum schedule decay. |
| `decoupled_weight_decay` | `false` | Apply `parameter * (1 - lr * weight_decay)` instead of adding decay to the gradient. |
| `maximize` | `false` | Reverse the objective gradient before applying decays. |

## Returns

An [Optimizer](/api/optim/step). Per-parameter state holds `step`, `first`,
`second`, and the scalar `mu_product` used for Nesterov mixing. The scalar is
serialized with checkpoints; `step_with_grads` and parameter groups are
supported.
