---
title: "Optimizer:step_with_grads"
---

```lua
Optimizer:step_with_grads(gradients, rate)
```

Applies one SGD or AdamW update with gradients supplied by the caller. The
optimizer uses the same parameter groups and state as
[`step`](/api/optim/step). The parameter `.grad` fields are preserved.

## Parameters

`gradients` is a dense array in [`parameters()`](/api/optim/parameters)
order. Each FP32 tensor must match its parameter's shape and device. Use
`false` in a slot to skip that parameter and its optimizer state. Gradient
storage must be separate from the parameters that this call updates.
`rate` optionally overrides the rate for groups that inherit the default.

```lua
local sm = require("snowmoon")
local weight = sm.tensor({ 3 }, {}, { requires_grad = true })
local optimizer = sm.optim.SGD({ weight }, { lr = 0.25 })
local function loss(value) return value * value end
local gradients = { sm.grad(loss)(weight) }
local clipped, norm = sm.optim.clip_by_global_norm(gradients, 2)
optimizer:step_with_grads(clipped)
print(("%.1f %.1f"):format(norm, weight:get()))
```

```text
6.0 2.5
```
