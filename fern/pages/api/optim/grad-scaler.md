---
title: "sm.optim.GradScaler"
---

```lua
sm.optim.GradScaler(options)
sm.optim.MasterWeights(parameters, options)
MasterWeights:step(optimizer, options)
GradScaler:get_scale()
GradScaler:scale(loss)
GradScaler:step(optimizer, options)
GradScaler:step_with_grads(optimizer, gradients, options)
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

`step_with_grads(optimizer, gradients, options)` applies the same scaled
unscaling, clipping, finite checks, backoff, and `lr` override to a dense
explicit gradient array (with `false` for missing gradients) instead of reading
parameter `.grad` buffers. Gradients must be FP32 tensors matching optimizer
parameter shapes and devices; input gradient tensors are not modified. It
rejects a pending `unscale_(optimizer)` for the same optimizer.

Custom loops can use `unscale` with a dense gradient array and `false`
for missing gradients. It returns `nil` on overflow. Then call
`update(applied)`. `unscale_(optimizer)` instead unscales the optimizer
parameters' `.grad` tensors in place under no-grad, returns whether every
gradient is finite, and records that this optimizer has been unscaled.
A following `step(optimizer)` reuses those in-place unscaled gradients (avoiding
a second scaling), revalidates the gradients actually queued for application
(including in-place clipping, replaced gradient tensors, and modified values)
before and after optional clipping, skips the update and backs off the scale if any are
nonfinite, and otherwise applies the update. Calling
`unscale_(optimizer)` twice before `step` or `update` raises; `update` clears
the recorded state. Save the scaler as a checkpoint component with your
optimizer. The restore methods require matching growth and backoff settings.
Applying a restored state clears pending unscale bookkeeping. Resume with
fresh gradients. `prepare_load_state_dict` validates and returns an apply
closure.

## `sm.optim.MasterWeights(parameters, options)`

Wraps a dense array of independent low-precision (`float16`/`bfloat16`) or
`float32`/`float64` CPU/CUDA parameter tensors with separate master leaf tensors
for optimizer updates. `options.dtype` selects master precision (`"float32"`
default or `"float64"`); float64 sources require float64 masters. `options.device`
selects master storage: `"source"` (default, per-source device), `"cpu"`, or
`"cuda"`. `device = "cpu"` keeps optimizer parameters and optimizer state in
CPU memory while model parameters remain on CUDA; `load_from_model`,
`sync_gradients`, and `copy_to_model` move values and gradients between source
and master devices with dtype conversion before or after the transfer.
`sync_gradients` validates source gradient shape and device before atomically
replacing master gradients, so invalid entries cannot partially mutate
offloaded masters. State dictionaries preserve master dtype and diagnostic
device checks; restore moves values onto each configured master device.

Methods:

- `master:parameters()` returns a dense copy of the master parameter array.
- `master:load_from_model()` copies source values into the selected master
  dtype.
- `master:sync_gradients()` validates every source `.grad` before atomically
  replacing master gradients, casting gradients to the selected master dtype;
  missing source gradients clear the corresponding master gradient.
- `master:copy_to_model()` writes master values back into source parameters
  using each parameter's original dtype.
- `master:step(optimizer, options)` validates that the optimizer owns exactly
  the master parameters, calls `sync_gradients()`, applies `optimizer:step()`
  (or `options.scaler:step(optimizer)` when a `GradScaler` is supplied), and
  copies applied master updates back to the model unless
  `options.copy_to_model = false`. It returns whether an update was applied,
  so a scaled overflow skips both optimizer mutation and model copy.
- `master:state_dict()`, `master:prepare_load_state_dict(state)`, and
  `master:load_state_dict(state)` validate and checkpoint the masters and their
  dtype as a checkpoint component; restores require matching master dtype.

Pass `master:parameters()` to an optimizer, and use the returned wrapper in
`sm.checkpoint` component maps. With FP32 masters, assign scaled source
gradients, call `sync_gradients()`, run `scaler:step(optimizer)` (nonfinite
gradients skip the update and back off scale), then
`copy_to_model()`. Restoring masters does not implicitly overwrite the model;
call `copy_to_model()` after loading model and master components when the
low-precision model should reflect the restored masters.
