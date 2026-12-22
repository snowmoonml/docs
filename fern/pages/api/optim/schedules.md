---
title: "Learning rate schedules"
---

```lua
sm.optim.schedules.warmup_cosine(options)
sm.optim.schedules.cosine_decay(options)
sm.optim.schedules.step_decay(options)
```

Each constructor returns a function of the number of completed optimizer
updates. Evaluate it once per effective batch.

- `warmup_cosine` takes `peak_lr`, `min_lr`, `warmup_steps`, and
  `total_steps`. It reaches the peak after warmup and holds the minimum
  from the final step onward.
- `cosine_decay` uses `initial_lr`, `min_lr`, and `decay_steps`.
- `step_decay` takes `initial_lr`, `step_size`, and `gamma` (default
  `0.1`). It multiplies the rate by gamma every step interval.

Save the settings and completed update count for exact schedule reconstruction.
