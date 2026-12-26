---
title: "sm.checkpoint.load"
---

```lua
sm.checkpoint.load(path, components)
```

Restores named components into objects created by the caller.

## Parameters

Supply the same component names. Tensor destinations must match saved shape and dtype. A module loads into its registered tensors. Custom components prepare a commit function from saved state. [Module:load_state_dict](/api/nn/module-load-state-dict)

With a model and its optimizer in the same checkpoint, moments are matched by each parameter's full path. Keep the optimizer group assignments and settings when resuming. An optimizer saved by itself is restored in parameter order.

## Returns

No values. Existing destinations are updated after validation.

## Errors

Reports missing and unexpected components and incompatible tensor or custom states before applying prepared updates. All components are prepared/validated before any commit callback runs. A custom component's prepare callback must return a commit that applies its staged state without failure; if a custom commit still raises during application, any earlier commits may already have run, so treat the process as requiring a fresh restore from the last verified checkpoint rather than assuming rollback.
