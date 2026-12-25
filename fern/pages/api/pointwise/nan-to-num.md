---
title: "sm.nan_to_num"
---

```lua
sm.nan_to_num(input, options)
Tensor:nan_to_num(options)
```

Replaces NaN, positive infinity, and negative infinity values. Options accept
finite numeric `nan` (default `0`), `posinf`, and `neginf`; omitted infinity
replacements use the dtype's maximum finite magnitude. Supports FP32/FP64/BF16.
