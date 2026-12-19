---
title: "sm.nn.log_softmax"
---

```lua
sm.nn.log_softmax(input, axis)
```

Computes log probabilities along an axis. The computation subtracts the axis maximum before exponentiation so large finite logits and very small probabilities can be handled without first rounding the probabilities to FP32.

## Parameters

`input` is an FP32 tensor. `axis` is a 1-based dimension and defaults to the final axis. A finite scalar produces zero.

## Returns

A new FP32 tensor with the input shape and device. Exponentiating its values and summing along the selected axis gives one for each finite slice, up to rounding.

## Errors

Raises for an invalid axis or an empty reduction axis.

## Example

```lua
local sm = require("snowmoon")
local logits = sm.tensor({1000, -1000})
local log_prob = sm.nn.log_softmax(logits)
print(log_prob:get(1), log_prob:get(2)) -- 0  -2000
```
