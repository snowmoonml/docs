---
title: "sm.nn.Embedding"
---

```lua
sm.nn.Embedding(classes, width, seed, device, options)
layer(indices)
```

Looks up one learned row per index.

## Parameters

`classes` and `width` are positive integers. When omitted, `seed` uses Lua's `math.random` and `device` defaults to `"cpu"`. `options.padding_index = 0` enables zero padding. Forward takes an `int32` or `int64` tensor of IDs on the weight device. Use [sm.indices](/api/tensor/indices) to construct it.

## Returns

A callable [Module](/api/nn/module) with a trainable `weight` of shape `{classes, width}`. Forward appends a final axis of size `width` to the index shape. Repeated IDs accumulate gradients into the same row. With padding enabled, zero produces a zero row and contributes no weight gradient.

## Errors

IDs outside `1..classes` raise an error. If padding is enabled, zero is also valid. Unsupported index dtypes, mismatched devices, and unknown constructor options raise errors.

## Example

```lua
local sm = require("snowmoon")
local embedding = sm.nn.Embedding(3, 2, 17, "cpu", {padding_index = 0})
local vectors = embedding(sm.indices({2, 0}))
print(vectors:get(2, 1), vectors:get(2, 2)) -- 0  0
```
