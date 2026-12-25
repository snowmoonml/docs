---
title: "sm.nn.Unflatten"
---

```lua
sm.nn.Unflatten(dim, unflattened_size)
```

Reshapes one input axis into multiple axes at call time. `dim` is a positive
one-based integer and `unflattened_size` is a nonempty dense array of positive
integers whose product must equal the selected input extent. Leading and
trailing axes are preserved and reshaping remains differentiable.
