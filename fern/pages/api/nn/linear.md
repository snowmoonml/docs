---
title: "sm.nn.Linear"
---

```lua
sm.nn.Linear(input_features, output_features, seed, device, use_bias)
sm.nn.Linear(input_features, output_features, options)
layer(input)
sm.nn.linear(input, weight, bias)
```

Applies `input · weightᵀ + bias` along the final axis.

## Parameters

Feature counts are positive integers. If `seed` is omitted, initialization draws from Lua's `math.random`. `device` defaults to `"cpu"`. Pass `false` for `use_bias` to omit the bias.

The options form accepts `seed`, `device`, `weight`, and `bias`. Supply FP32 leaf tensors with the shapes below to bind existing parameters. Each supplied tensor keeps its identity and gradient tracking. Device defaults to the device of a supplied tensor, or `"cpu"` when neither is supplied. All parameters must be on that device. Set `bias = false` to omit the bias. An omitted bias is initialized to zero.

## Returns

A callable [Module](/api/nn/module). `layer.weight` is a trainable FP32 tensor of shape `{output_features, input_features}`, initialized uniformly between `-sqrt(6 / input_features)` and `sqrt(6 / input_features)`. The optional trainable FP32 `layer.bias` has shape `{output_features}` and starts at zero.

## Shapes and dtypes

Input can be a vector `{input_features}`, a batch `{batch, input_features}`, or a higher-rank tensor. Forward preserves all leading axes and replaces the final extent with `output_features`. Use an FP32 input on the weight device for an ordinary forward. [Matmul dtype rules](/api/tensor/matmul)

## Example

```lua
local sm = require("snowmoon")
local layer = sm.nn.Linear(3, 2, 17)
local batch = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local shape = layer(batch):shape()
print(shape[1], shape[2]) -- 2  2
```
