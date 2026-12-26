---
title: "sm.optim.GradScaler"
---

```lua
sm.optim.GradScaler(options)
sm.optim.MasterWeights(parameters)
GradScaler:get_scale()
GradScaler:scale(loss)
GradScaler:step(optimizer, options)
GradScaler:unscale(gradients)
GradScaler:unscale_(optimizer)
GradScaler:update(applied)
GradScaler:state_dict()
GradScaler:prepare_load_state_dict(state)
GradScaler:load_state_dict(state)
```

Dynamic loss scaling for FP16 training with a single-element FP32 loss
and FP32 optimizer gradients. The defaults are `initial_scale = 65536`,
`growth_interval = 2000`, `growth_factor = 2`, and `backoff_factor = 0.5`.

Call `scale(loss):backward()` for each microbatch at the same scale.
`step` unscales gradient copies, checks them for nonfinite values, then
applies the update only when they are finite. It returns whether the
update ran and adjusts the scale. Options are `lr`, `max_grad_norm`, and
`max_grad_value` (global elementwise clipping to `[-max_grad_value,
max_grad_value]` after optional norm clipping) and `norm_type` (positive
finite or `math.huge`, default `2`; requires `max_grad_norm`). Advance
step-based schedules only on a successful update.

Custom loops can use `unscale` with a dense gradient array and `false`
for missing gradients. It returns `nil` on overflow. Then call
`update(applied)`. `unscale_(optimizer)` instead unscales the optimizer
parameters' `.grad` tensors in place under no-grad, returns whether every
gradient is finite, and records that this optimizer has been unscaled.
A following `step(optimizer)` reuses those in-place unscaled gradients (avoiding
a second scaling), skips the update and backs off the scale when they were
nonfinite, and otherwise applies optional clipping and the update. Calling
`unscale_(optimizer)` twice before `step` or `update` raises; `update` clears
the recorded state. Save the scaler as a checkpoint component with your
optimizer. The restore methods require matching growth and backoff
settings. `prepare_load_state_dict` validates and returns an apply closure.

## `sm.optim.MasterWeights(parameters)`

Wraps a dense array of independent low-precision (`float16`/`bfloat16`) or
`float32` CPU/CUDA parameter tensors with separate FP32 master leaf tensors for
optimizer updates. All masters stay on their source device.

Methods:

- `master:parameters()` returns a dense copy of the FP32 master array.
- `master:load_from_model()` copies source values into the masters, rounding
  low-precision parameters to FP32.
- `master:sync_gradients()` validates every source `.grad` before atomically
  replacing master gradients, casting gradients to FP32; missing source
  gradients clear the corresponding master gradient.
- `master:copy_to_model()` writes master values back into source parameters
  using each parameter's original dtype.
- `master:state_dict()`, `master:prepare_load_state_dict(state)`, and
  `master:load_state_dict(state)` validate and checkpoint the FP32 masters as a
  checkpoint component.

Pass `master:parameters()` to an optimizer, and use the returned wrapper in
`sm.checkpoint` component maps. GradScaler composes naturally: assign/scale
source gradients, call `sync_gradients()`, run `scaler:step(optimizer)` on the
FP32 masters (non-finite gradients skip atomically and back off scale), then
`copy_to_model()`. Restoring masters does not implicitly overwrite the model;
call `copy_to_model()` after loading model and master components when the
low-precision model should reflect the restored masters.
