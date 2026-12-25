---
title: "Module:requires_grad_"
---

```lua
Module:requires_grad_(flag)
Module:freeze()
Module:unfreeze()
Module:is_training()
```

Sets gradient tracking on every unique registered parameter (default true) and returns the module; requires eager execution.


`freeze()`/`unfreeze()` set parameter gradient tracking false/true and return
the module. `is_training()` reports whether training mode resolves to true.
