---
title: "sm.optim.GradScaler"
---

```lua
sm.optim.GradScaler(options)
GradScaler:get_scale()
GradScaler:scale(loss)
GradScaler:step(optimizer, options)
GradScaler:unscale(gradients)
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
update ran and adjusts the scale. Options are `lr` and `max_grad_norm`.
Advance step-based schedules only on a successful update.

Custom loops can use `unscale` with a dense gradient array and `false`
for missing gradients. It returns `nil` on overflow. Then call
`update(applied)`. Save the scaler as a checkpoint component with your
optimizer. The restore methods require matching growth and backoff
settings. `prepare_load_state_dict` validates and returns an apply closure.
