---
title: "sm.logical_not"
---

```lua
sm.logical_not(input)
Tensor:logical_not()
Tensor:logical_and(other)
Tensor:logical_or(other)
Tensor:logical_xor(other)
sm.logical_and(left, right)
sm.logical_or(left, right)
sm.logical_xor(left, right)
```

Boolean logical operations over boolean or numeric tensor inputs, treating
nonzero values as true and returning boolean tensors with broadcast shapes.
