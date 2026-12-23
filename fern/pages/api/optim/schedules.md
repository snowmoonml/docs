---
title: "Learning rate schedules"
---

```lua
sm.optim.schedules.warmup_cosine(options)
sm.optim.schedules.warmup_linear(options)
sm.optim.schedules.cosine_decay(options)
sm.optim.schedules.linear_decay(options)
sm.optim.schedules.step_decay(options)
```

Each constructor returns a function of the number of completed optimizer
updates. Evaluate it once per effective batch.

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

All schedules clamp at their minimum from the final step onward and reject
negative or non-integer update counts. Save the settings and completed update
count for exact schedule reconstruction.
