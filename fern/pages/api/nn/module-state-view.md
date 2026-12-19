---
title: "Module:state_view"
---

```lua
Module:state_view()
```

Returns the same dotted keys as `state_dict()`, with detached tensors that share the model's backing storage. Creating the view allocates no tensor data. Subsequent model updates are visible through the view, and in-place writes through the view modify the model.

Use `state_dict()` to keep values across optimizer steps. [Module:state_dict](/api/nn/module-state-dict)
