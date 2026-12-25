---
title: Parameter groups
---

Use parameter groups when one optimizer should use different settings for different tensors. SGD, Adam, AdamW, Adamax, NAdam, Adadelta, Adafactor, Shampoo, RMSprop, and Adagrad take a dense array of group tables. Each group needs a `params` array. Other fields override the optimizer's defaults for that group. LBFGS accepts only a single flat parameter array and rejects parameter groups.

```lua
-- Optimizer:add_param_group(group)
local optimizer = sm.optim.AdamW({
    { params = { layer.weight } },
    { params = { layer.bias }, weight_decay = 0 },
}, { lr = 1e-3, weight_decay = 0.1 })
```

A parameter can appear in one group only and can be listed there once. Separate groups must use separate backing storage. Settings and membership are copied when constructing the optimizer.

`optimizer:step(rate)` updates the default learning rate for one step. A group with an explicit `lr` keeps its configured rate. When restoring a checkpoint, rebuild the optimizer with the same options, group order, and parameter order. [Optimizer state](/api/optim/state-dict) · [Save and resume training](/checkpoints)


`optimizer:add_param_group({ params = { ... }, ... })` appends a new parameter
group with validated overrides, enforcing leaf tensors, unique membership, and
separate backing storage; it updates grouping/state-dict layout immediately.
