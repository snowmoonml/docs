---
title: "Optimizer:load_state_dict"
---

```lua
Optimizer:load_state_dict(data)
```

Validates and applies a saved optimizer state.

## Parameters

`data` is a snapshot from [state_dict](/api/optim/state-dict). Restore into an optimizer with the matching kind, settings and parameter layout.

## Returns

No values. Restores optimizer state without replacing the parameter values.
