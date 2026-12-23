---
title: "Optimizer:step"
---

```lua
Optimizer:step(learning_rate)
```

Updates parameters whose `.grad` fields contain a gradient. `sm.optim.LBFGS` instead uses `optimizer:step(closure)`; see [LBFGS](/api/optim/lbfgs).

## Parameters

Optional `learning_rate` overrides the default rate for this update. Groups with their own explicit `lr` keep that rate. Gradient shape, dtype, and device must match its parameter.

## Returns

No values. Parameters and optimizer state are updated in place.
