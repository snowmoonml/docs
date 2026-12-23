---
title: "sm.optim.Adafactor"
---

```lua
sm.optim.Adafactor(parameters, options)
```

Creates an Adafactor optimizer with factored second-moment estimates for
multidimensional parameters. With no compatibility options it follows
`torch.optim.Adafactor` from PyTorch 2.16: adaptive per-parameter step scaling,
optional decoupled weight decay, update RMS clipping, and automatic dtype
epsilon when requested. Explicitly passing any HuggingFace compatibility option
(`relative_step`, `scale_parameter`, `warmup_init`, `beta1`, `clip_threshold`,
or the `decay_rate` alias), or setting `compat = "huggingface"`, selects the
HuggingFace `transformers.optimization.Adafactor` formula and defaults while
leaving default PyTorch behavior unchanged.

## Parameters

`parameters` is a dense array of FP32/FP64 leaf tensors or
[parameter groups](/api/optim/parameter-groups). A flat tensor list ignores
duplicate entries.

| Option | Default | Behavior |
| --- | --- | --- |
| `compat` | `"pytorch"` | `"pytorch"` uses PyTorch 2.16 semantics. `"huggingface"` uses HuggingFace semantics. When omitted, any explicitly supplied HuggingFace option switches to `"huggingface"`; explicitly requesting `compat = "pytorch"` together with a HuggingFace option is an error. |
| `lr` | `0.01` PyTorch / `false` HF relative-step | PyTorch: base learning rate, cap on `rho_t = min(lr, 1 / sqrt(step))`, and weight-decay coefficient. HF: must be `false` (representing Python `None`) when `relative_step = true`; must be a finite non-negative number when `relative_step = false`. HF weight decay uses the effective step-size scale. |
| `beta2_decay` | `-0.8` | Exponent used for moment interpolation; finite and non-positive. HF code calls this `decay_rate`; the input alias `decay_rate` is accepted in HF mode and maps to this canonical setting. Setting both aliases is an error. |
| `eps` | `{ false, 1e-3 }` PyTorch / `{ 1e-30, 1e-3 }` HF | Dense two-element array `{ epsilon1, epsilon2 }`. PyTorch: `epsilon1 = false` selects the parameter dtype epsilon (`2^-23` for FP32, `2^-52` for FP64); HF defaults to `1e-30`. `false` remains accepted in HF mode as a Snowmoon extension resolving to the dtype epsilon. `epsilon2` floors the parameter RMS scale. |
| `d` | `1` | PyTorch update RMS clipping threshold; finite and at least `1`. In HF mode `clip_threshold` is used instead. |
| `relative_step` | `true` | HF compatibility option. When true, the relative step is `min(min_step, 1 / sqrt(step))` with `min_step = 1e-2`, or `1e-6 * step` when `warmup_init = true`; manual `lr` is rejected. When false, the supplied `lr` is used. Ignored by the default PyTorch mode. |
| `scale_parameter` | `true` | HF compatibility option. When true, the relative step is multiplied by `max(epsilon2, RMS(parameter))`; when false, the parameter scale is `1`. |
| `warmup_init` | `false` | HF compatibility option. Selects `min_step = 1e-6 * step` for `relative_step = true`; requires `relative_step = true`. |
| `beta1` | `false` | HF compatibility option. `false` disables the first moment (Python `None`). A finite value in `[0, 1)` enables an `exp_avg` first-moment buffer and applies `beta1 * old + (1 - beta1) * update` after clipping/scaling the update. |
| `clip_threshold` | `1` | HF compatibility option. Positive finite threshold for clipping update RMS: divide by `max(1, RMS(update) / clip_threshold)`. |
| `weight_decay` | `0` | Decoupled weight decay coefficient, finite and non-negative. PyTorch decays by `lr * weight_decay`; HF decays by the effective scaled `lr` (including relative-step and parameter-scale factors). |
| `maximize` | `false` | Reverse the objective gradient before updating moments and the update term. This is a Snowmoon extension also available in HF mode. |

Unknown options are rejected. `step(learning_rate)` can override `lr` for
groups that inherit the optimizer default without mutating saved settings; in
HF `relative_step = true` mode a manual step-rate override is rejected.

## State and update

For each active parameter, `step` advances a one-based `step` counter. A
parameter with rank greater than 1 stores factored row and column moments:

- `row_var`: parameter shape with the last dimension set to `1`, holding a
  moving average of squared-gradient means along the last axis.
- `col_var`: parameter shape with the penultimate dimension set to `1`,
  holding a moving average along the penultimate axis.

Their broadcast product estimates the second moment; in PyTorch mode it is
divided by the clamped mean of `row_var` and clamped before the inverse square
root. Rank-1 and scalar parameters store a full-shape `variance` buffer instead.
When `beta1` is enabled, each parameter also stores a full-shape `exp_avg`
first-moment buffer. `state_dict`, `load_state_dict`, and named checkpoints
validate the state schema for each parameter shape and preserve the settings
by value, including `compat`, `beta1`, and the `eps` tuple.

In PyTorch mode the parameter scale is
`alpha = max(epsilon2, RMS(parameter)) * min(lr, 1 / sqrt(step))`; the update is
divided by `max(1, RMS(update) / d)` and the parameter decays by
`lr * weight_decay` before subtracting the update.

In HF mode the update follows HuggingFace's implementation: `epsilon1` is added
to squared gradients before the row/column moments, `epsilon2` floors the
parameter RMS when `scale_parameter` is enabled, the relative step follows
`relative_step`/`warmup_init`, the row-normalized factored inverse square root is
computed as in HuggingFace/Fairseq, the update is clipped by `clip_threshold` and
multiplied by the effective scaled learning rate, then optionally passed through
the `beta1` first moment, and weight decay uses the same effective learning
rate. `maximize = true` negates the gradient before either mode's calculations
while keeping weight decay unchanged. Snowmoon does not persist HuggingFace's
diagnostic scalar `RMS` state entry because it is recomputed from the parameter
each step and is not used by the updates.

## Example

```lua
local sm = require("snowmoon")
local weight = sm.tensor({ 1.25, -0.75, 0.5 }, { 3 }):requires_grad_()
local optimizer = sm.optim.Adafactor({ weight }, { lr = 0.02 })
optimizer:step_with_grads({ sm.tensor({ 0.3, -0.01, 1.4 }, { 3 }) })
print(("%.5f %.5f %.5f"):format(weight:get(1), weight:get(2), weight:get(3)))
```

```text
1.23220 -0.73220 0.48220
```

```lua
local sm = require("snowmoon")
-- HuggingFace manual mode with first moment and scaled learning rate.
local weight = sm.tensor({ 1.25, -0.75 }, { 2 }):requires_grad_()
local optimizer = sm.optim.Adafactor({ weight }, {
    relative_step = false, scale_parameter = true, lr = 1e-3,
    beta1 = 0.9, weight_decay = 0.01,
})
optimizer:step_with_grads({ sm.tensor({ 0.3, -0.01 }, { 2 }) })
```

## Compatibility notes

With no HuggingFace options, option names, defaults, state layout, and update
formulas match PyTorch 2.16 `torch.optim.Adafactor`, including float32/float64
state and highest-rank-2 factorization. Explicit HuggingFace options follow
`transformers.optimization.Adafactor` v4.30.2/v5.27.1 semantics (cross-checked
against the Fairseq implementation with the same core update), including
`relative_step`, `scale_parameter`, `warmup_init`, `beta1`, `clip_threshold`,
`decay_rate`, and `eps` defaults in HF mode; trajectories are verified against
actual HuggingFace optimizer runs. Differences from HuggingFace/Transformers:
parameters are limited to FP32/FP64 (no half/bfloat16 casting path),
`lr = false` and `beta1 = false` represent Python `None`, `maximize` is a
Snowmoon extension, only the input alias `decay_rate` is accepted (state
settings store canonical `beta2_decay`), and `AdafactorSchedule`/`foreach` are
not exposed. Parameter groups, explicit gradients, `step_with_grads`, state
dictionaries, and named checkpoint integration are supported in both modes.
