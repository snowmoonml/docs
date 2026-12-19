---
title: Build a model from layers
description: Compose a module, train with AdamW, and inspect its predictions.
---

Train a small classifier on four points with two features each. The first
layer maps the two inputs to eight hidden features. ReLU applies a
nonlinearity, and the second layer returns two class logits per point.

Save this as `classifier.lua` and run `snowmoon run classifier.lua`.

```lua
local sm = require("snowmoon")
local nn = sm.nn
local hidden = nn.Linear(2, 8, 1729)
local relu = nn.ReLU()
local classifier = nn.Linear(8, 2, 1730)

local model = nn.Module(function(self, inputs)
    return self.classifier(self.relu(self.hidden(inputs)))
end)
model:register_module("hidden", hidden)
model:register_module("relu", relu)
model:register_module("classifier", classifier)

local inputs = sm.tensor({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2})
local targets = sm.indices({1, 2, 2, 1})
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.05 })
local history = {}

local function loss()
    return nn.cross_entropy(model(inputs), targets)
end

history[1] = sm.no_grad(loss):get()
for step = 1, 150 do
    optimizer:zero_grad()
    loss():backward()
    optimizer:step()
    if step % 10 == 0 then
        history[#history + 1] = sm.no_grad(loss):get()
    end
end

local logits = sm.no_grad(function() return model(inputs) end)
local hits = 0
for row = 1, inputs:shape()[1] do
    local prediction = logits:get(row, 1) >= logits:get(row, 2) and 1 or 2
    if prediction == targets:get(row) then hits = hits + 1 end
end
print(("loss %.4f to %.4f | %d/4 training points correct"):format(
    history[1], history[#history], hits))
```

Registering the child layers lets `model:parameters()` collect their weights
for the optimizer and gives `model:named_parameters()` paths like
`hidden.weight` and `classifier.bias`.

`cross_entropy` takes raw logits of shape `{batch, classes}` and an integer vector
of one-based class labels. Use `sm.indices` for the labels and pass the model
output directly. The accuracy printed here is for the four training points.

If you run the example in Notebook with the engine on `LUA_PATH`, add
`snowmoon.plot(history, "Training loss")` before the end of the same cell.
The first point is the initial loss. Each subsequent point represents
ten updates. See [Notebook output](/notebook-output) for more ways to
inspect results.

Continue with [checkpointing](/checkpoints) to save training state or
pick a [dataset example](/examples) for a larger model.
Look up [layer shapes and optimizer defaults](/nn-reference) as you adapt the model.
