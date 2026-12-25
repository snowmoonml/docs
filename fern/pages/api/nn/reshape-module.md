---
title: "sm.nn.Reshape"
---

```lua
sm.nn.Reshape(shape)
```

Callable module that reshapes tensors to a fixed nonempty dense target shape of
positive integers. Element-count mismatches raise an error; gradients propagate
through the reshape.
