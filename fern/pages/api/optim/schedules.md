---
title: "Learning rate schedules"
---

```lua
sm.optim.schedules.constant(options)
sm.optim.schedules.warmup_cosine(options)
sm.optim.schedules.warmup_linear(options)
sm.optim.schedules.cosine_decay(options)
sm.optim.schedules.linear_decay(options)
sm.optim.schedules.step_decay(options)
sm.optim.schedules.exponential_decay(options)
sm.optim.schedules.polynomial_decay(options)
sm.optim.schedules.cosine_restarts(options)
sm.optim.schedules.warmup_cosine_restarts(options)
sm.optim.schedules.warmup_polynomial(options)
sm.optim.schedules.one_cycle(options)
sm.optim.schedules.warmup_multistep(options)
sm.optim.schedules.multistep_decay(options)
sm.optim.schedules.inverse_sqrt(options)
sm.optim.schedules.warmup_inverse_sqrt(options)
sm.optim.schedules.warmup_exponential(options)
sm.optim.schedules.warmup_constant(options)
sm.optim.schedules.warmup_step(options)
sm.optim.schedules.warmup_stable_decay(options)
sm.optim.schedules.warmup_stable_decay_stateful(settings)
```

Each constructor returns a function of the number of completed optimizer
updates. Evaluate it once per effective batch.

- `constant` takes `initial_lr` and always returns that value after validating
  non-negative integer update counts.
- `warmup_cosine` takes `peak_lr`, `min_lr`, `warmup_steps`, and
  `total_steps` (and optional `initial_lr`). It reaches the peak after warmup
  and follows a cosine curve to the minimum at `total_steps`.
- `warmup_linear` uses the same options with linear warmup followed by linear
  decay to the minimum at `total_steps`, matching HuggingFace's linear warmup
  schedule when `initial_lr` and `min_lr` are zero.
- `cosine_decay` uses `initial_lr`, `min_lr`, and `decay_steps`.
- `linear_decay` uses the same options with a linear decrease from
  `initial_lr` to `min_lr`.
- `step_decay` takes `initial_lr`, `step_size`, and `gamma` (default
  `0.1`). It multiplies the rate by gamma every step interval.
- `exponential_decay` takes `initial_lr`, optional `min_lr` (default `0`), and
  `gamma` (default `0.9`, bounded `<= 1`); returns `max(min_lr, initial_lr * gamma^step)`.
- `multistep_decay` takes `initial_lr`, a strictly increasing dense
  `milestones` array of positive integers, and `gamma` (default `0.1`, `<= 1`),
  multiplying by gamma at each passed milestone.
- `inverse_sqrt` takes `initial_lr` and returns `initial_lr / sqrt(max(1, step))`.
- `warmup_inverse_sqrt` takes `peak_lr`, `warmup_steps`, and optional
  `initial_lr`, warming up linearly then decaying by `sqrt(warmup / step)`.
- `warmup_multistep` takes `peak_lr`, `warmup_steps`, strictly increasing
  positive `milestones`, and `gamma` (default `0.1`), warming up linearly then
  decaying by gamma at each milestone offset after warmup.
- `one_cycle` takes `max_lr`, `total_steps`, optional `pct_start` (default
  `0.3`), `initial_lr` (default `max_lr / 25`), and `final_lr`; warms linearly
  then decays linearly to `final_lr` over the remaining steps.
- `warmup_polynomial` takes `peak_lr`, `warmup_steps`, `total_steps`,
  optional `initial_lr`/`min_lr`, and positive `power`, warming up linearly then
  polynomially decaying to `min_lr` at `total_steps`.
- `warmup_cosine_restarts` takes `peak_lr`, `warmup_steps`, positive
  `period_steps`, and optional `initial_lr`/`min_lr`, warming up linearly then
  repeating cosine cycles between peak and minimum.
- `cosine_restarts` takes `initial_lr`, optional `min_lr`, and positive
  `period_steps`, repeating a full cosine cycle every `period_steps` updates.
- `polynomial_decay` takes `initial_lr`, optional `min_lr` (default `0`),
  positive `decay_steps`, and optional `power` (default `1`), interpolating
  toward `min_lr` with polynomial decay.
- `warmup_constant` takes `peak_lr`, `warmup_steps`, and optional `initial_lr`
  (default `0`), linearly warming up then holding `peak_lr`.
- `warmup_exponential` takes `peak_lr`, `min_lr`, `warmup_steps`, `gamma`
  (default `0.9`), and optional `initial_lr`, then multiplies by `gamma` each
  update after warmup.
- `warmup_step` uses linear warmup followed by a `step_size` interval decay
  with `gamma` (default `0.1`).
- `warmup_stable_decay` uses linear warmup (`initial_lr` to `peak_lr`), a
  `stable_steps` plateau at `peak_lr`, then `decay_steps` toward `min_lr` with
  `decay = "linear" | "cosine" | "sqrt"` (default linear).

- `warmup_stable_decay_stateful` constructs a callable WSD schedule object
  with the same settings as `warmup_stable_decay`. Calling the object with
  `completed_updates` validates nonnegative integer counts and cannot move
  backwards relative to the last recorded callable step; `:value(step)` is a
  pure lookup and `:current()` reads the LR at the recorded step. It supports
  `:extend({ stable_steps = ..., decay_steps = ... })` before decay has started
  (new horizons must be `>=` existing horizons and at least one must grow;
  values already visited remain unchanged and the decay phase shifts), plus
  `:state_dict()` / `:prepare_load_state_dict(state)` / `:load_state_dict(state)`
  for checkpoint components. Loading accepts an extension-compatible saved
  schedule (same warmup/peak/min/decay settings and equal-or-larger horizons)
  and commits atomically; shrinking or mismatched settings are rejected.

All schedules clamp at their minimum from the final step onward and reject
negative or non-integer update counts. Save the settings and completed update
count for exact schedule reconstruction. Stateful WSD checkpoints can be saved
with model/optimizer components via `sm.checkpoint.save`/`load`; resumed
schedules reproduce the uninterrupted trajectory and can extend the stable
phase before decay begins.
