---
title: "sm.optim.Adagrad"
---

```lua
local optimizer = sm.optim.Adagrad(parameters, options)
```

Adagrad adds each squared gradient to a per-parameter accumulator. The
adjusted learning rate is `lr / (1 + (step - 1) * lr_decay)`, where
`step` counts updates for that parameter starting at 1.

## Parameters

`parameters` is a dense array of FP32 leaf tensors or
[parameter groups](/api/optim/parameter-groups). A flat tensor list
ignores duplicate entries.

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `0.01` | Base learning rate. |
| `lr_decay` | `0` | Per-parameter learning rate decay. |
| `weight_decay` | `0` | Adds `weight_decay * parameter` to the gradient before accumulation. |
| `initial_accumulator_value` | `0` | Starting value of the squared-gradient sum. |
| `eps` | `1e-10` | Positive denominator stabilizer. |
| `eps_in_sqrt` | `false` | Use `sqrt(sum + eps)` when enabled. The default is `sqrt(sum) + eps`. |
| `maximize` | `false` | Reverse the objective gradient before adding any weight decay. |

## Returns

An [Optimizer](/api/optim/step). State holds `step` and the FP32 `sum`
after a parameter first receives a gradient. Updates use dense FP32 gradients
on CPU or CUDA.
