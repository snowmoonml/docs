---
title: Train your first model
description: Fit a line with LuaJIT and learn the Snowmoon training loop.
---

Train a scalar weight to predict y = 2x from three examples. This runs on the CPU with no dataset download. You can also paste the Lua block into a Notebook cell after [loading the engine](/notebook#use-the-engine-in-a-cell).

Save the code as `train.lua`.

```lua
local sm = require("snowmoon")
local inputs = sm.tensor({1, 2, 3})
local targets = sm.tensor({2, 4, 6})
local weight = sm.tensor({0}, {}, { requires_grad = true })
local optimizer = sm.optim.SGD({weight}, { lr = 0.1 })

local function loss()
    local error = inputs * weight - targets
    return (error * error):mean()
end

for step = 1, 10 do
    optimizer:zero_grad()
    loss():backward()
    optimizer:step()
end

print(("weight %.4f | loss %.6f"):format(weight:get(), sm.no_grad(loss):get()))
```

```sh
snowmoon run train.lua
```

```text
weight 2.0000 | loss 0.000000
```

Each forward pass builds the graph for that step. `backward()` accumulates gradients in `weight.grad`, and `step()` updates the weight. Clear gradients at the beginning of the next update. To accumulate gradients across several microbatches, clear once before the first backward and step once after the last.

For a classification model with layers and held-out evaluation, run `make mnist` from the engine checkout. It downloads MNIST, trains a two-layer MLP, and evaluates the 10,000-image test split. [MNIST example](https://github.com/snowmoonml/snowmoonml/blob/main/examples/mnist/mlp_mnist.lua)

[Build a model from layers](/models) to learn how to combine modules and
train them with AdamW. Browse the [training examples](/examples) for text
and audio projects.
