---
title: "sm.nn.Parameter"
---

```lua
sm.nn.Parameter(values, shape, options)
```

Constructs a leaf tensor parameter from dense values and explicit shape.
Options accept `device`, `dtype` (`float32`/`float64`/`bfloat16`/etc.), and
boolean `requires_grad` (default `true`). Returns the tensor directly.
