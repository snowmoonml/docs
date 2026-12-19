---
title: "Optimizer:state_dict"
---

```lua
Optimizer:state_dict()
```

Snapshots optimizer settings and state.

## Returns

A table with `kind`, default `settings`, and `states` indexed by the order from `parameters()`. Grouped optimizers also include a `groups` array. Each entry records `count`, the effective `settings`, and `uses_default_lr`, which is `true` if that group inherits the default rate.
