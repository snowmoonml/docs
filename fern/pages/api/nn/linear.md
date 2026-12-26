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

The options form accepts `seed`, `device`, `dtype` (`"float32"`, `"float64"`, or `"bfloat16"`), `weight`, and `bias`. Supply leaf tensors matching `dtype` (or infer `dtype` from a supplied parameter) with the shapes below to bind existing parameters. Each supplied tensor keeps its identity and gradient tracking. Device defaults to the device of a supplied tensor, or `"cpu"` when neither is supplied. All parameters must be on that device. Set `bias = false` to omit the bias. An omitted bias is initialized to zero in the parameter dtype.

## Returns

A callable [Module](/api/nn/module). `layer.weight` is a trainable tensor of shape `{output_features, input_features}` in the requested dtype (FP32 by default), initialized uniformly between `-sqrt(6 / input_features)` and `sqrt(6 / input_features)`. The optional trainable `layer.bias` has shape `{output_features}`, starts at zero, and uses the same dtype.

## Shapes and dtypes

Input can be a vector `{input_features}`, a batch `{batch, input_features}`, or a higher-rank tensor. Forward preserves all leading axes and replaces the final extent with `output_features`. FP32, FP64, and BF16 inputs/parameters are supported with matching non-BF16 precision; float64 preserves output and gradient dtype on CPU/CUDA, while BF16 promotes to FP32 computation and keeps FP32 gradients. [Matmul dtype rules](/api/tensor/matmul)

## Example

```lua
local sm = require("snowmoon")
local layer = sm.nn.Linear(3, 2, 17)
local batch = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local shape = layer(batch):shape()
print(shape[1], shape[2]) -- 2  2
```
