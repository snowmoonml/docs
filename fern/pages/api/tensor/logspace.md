---
title: "sm.logspace"
---

```lua
sm.logspace(start, stop, steps, options)
```

Creates a one-dimensional logarithmic sequence with exponents from `start` to
`stop` in the chosen `base` (default `10`). `steps` defaults to `100` and may be
zero. Options accept `base` (positive and not 1), boolean `endpoint` (default
`true`), `dtype` (floating), `device`, and boolean `requires_grad`; options may
be passed as the third argument when `steps` is omitted.
