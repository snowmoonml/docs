---
title: Train with microbatches
description: Accumulate gradients from smaller batches before one optimizer update.
---

A microbatch is the portion of a batch you run through the model in one
forward and backward pass. The effective batch is all the examples
contributing to one optimizer update. Four microbatches of eight examples
give an effective batch of 32.

## Accumulate one update

Clear gradients once before the first microbatch. If the loss is a mean,
weight each microbatch by its share of the effective batch. The example
below uses microbatches of two and one examples. Save it as
`microbatches.lua` and run `snowmoon run microbatches.lua`.

```lua
local sm = require("snowmoon")
local weight = sm.tensor({0}, {}, { requires_grad = true })
local optimizer = sm.optim.SGD({weight}, { lr = 0.1 })
local batches = {sm.tensor({1, 2}), sm.tensor({3})}
local total = 3

optimizer:zero_grad()
for _, inputs in ipairs(batches) do
    local error = inputs * weight - 2 * inputs
    local contribution = (error * error):sum() / total
    contribution:backward()
end
optimizer:step()
print(("%.6f"):format(weight:get())) -- 1.866667
```

Dividing each summed loss by the example count is equivalent to multiplying
each microbatch mean by `microbatch_size / total`. If your recipe uses
gradient clipping, apply it after all microbatches and before the update.
Changing the split can change dropout draws and floating-point addition order.

For padded token batches, use cross-entropy with `reduction = "sum"` and divide each microbatch's summed loss by the total number of included targets in the effective batch. A short or heavily padded microbatch contributes in proportion to its valid tokens. [Masked cross-entropy](/api/nn/cross-entropy)

## Choose a size on CUDA

In the six-layer Shakespeare example, `--microbatch` must divide the
effective batch of 64. Use a smaller value when the larger split exceeds
device memory. Measure elapsed training time and peak allocated memory at
the same effective batch, context, precision, and validation schedule.
Keep the selected microbatch size when resuming that recipe.
[CUDA memory](/cuda#understand-the-memory-report) · [Checkpoint resume](/checkpoints)
