---
title: "sm.optim.RMSprop"
---

```lua
local optimizer = sm.optim.RMSprop(parameters, options)
```

RMSprop divides the gradient by a denominator based on an exponential
moving average of its square. Centered RMSprop subtracts the square of
the running gradient mean and floors the resulting variance at zero.
With momentum, the buffer accumulates normalized gradients and the current
learning rate scales the buffer to update the parameter.

## Parameters

`parameters` is a dense array of FP32 leaf tensors or
[parameter groups](/api/optim/parameter-groups). A flat tensor list
ignores duplicate entries.

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `0.01` | Learning rate. |
| `alpha` | `0.99` | Retained proportion of the moving averages, in `[0, 1]`. |
| `weight_decay` | `0` | Adds `weight_decay * parameter` to the gradient before accumulation. |
| `initial_accumulator_value` | `0` | Starting value of the squared-gradient average. |
| `eps` | `1e-8` | Positive denominator stabilizer. |
| `eps_in_sqrt` | `false` | Use `sqrt(variance + eps)` when enabled. The default is `sqrt(variance) + eps`. |
| `centered` | `false` | Track the gradient mean to estimate variance. |
| `momentum` | `0` | Retained proportion of the previous momentum buffer. |
| `maximize` | `false` | Reverse the objective gradient before adding any weight decay. |

## Returns

An [Optimizer](/api/optim/step). State holds `step` and `square_avg`, with
`grad_avg` for centered groups and `momentum_buffer` for groups with momentum.
State tensors and gradients use dense FP32 storage on CPU or CUDA.
