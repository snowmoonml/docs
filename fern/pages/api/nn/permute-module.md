---
title: "sm.nn.Permute"
---

```lua
sm.nn.Permute(axes)
```

Callable module that permutes tensor axes using a nonempty dense one-based
axes array. The axes length must match the input rank at call time; output
keeps gradients through the view/permute operation.
