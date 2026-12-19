---
title: "sm.checkpoint.load"
---

```lua
sm.checkpoint.load(path, components)
```

Restores named components into objects created by the caller.

## Parameters

Supply the same component names. Tensor destinations must match saved shape and dtype. A module loads into its registered tensors. Custom components prepare a commit function from saved state. [Module:load_state_dict](/api/nn/module-load-state-dict)

## Returns

No values. Existing destinations are updated after validation.

## Errors

Reports missing and unexpected components and incompatible tensor or custom states before applying prepared updates.
