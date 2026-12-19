---
title: "sm.nn.Linear"
---

```lua
sm.nn.Linear(input_features, output_features, seed, device, use_bias)
layer(input)
```

Applies `input · weightᵀ + bias` along the final axis.

## Parameters

Feature counts are positive integers. If `seed` is omitted, initialization draws from Lua's `math.random`. `device` defaults to `"cpu"`. Pass `false` for `use_bias` to omit the bias.

## Returns

A callable [Module](/api/nn/module). The input's final extent is `input_features`. The output replaces it with `output_features`. `layer.weight` is a trainable FP32 tensor of shape `{output_features, input_features}`, initialized uniformly between `-sqrt(6 / input_features)` and `sqrt(6 / input_features)`. The optional trainable FP32 `layer.bias` has shape `{output_features}` and starts at zero.

## Example

```lua
local sm = require("snowmoon")
local layer = sm.nn.Linear(3, 2, 17)
local batch = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local shape = layer(batch):shape()
print(shape[1], shape[2]) -- 2  2
```
