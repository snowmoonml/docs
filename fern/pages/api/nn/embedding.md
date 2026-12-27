---
title: "sm.nn.Embedding"
---

```lua
sm.nn.Embedding(classes, width, seed, device, options)
sm.nn.Embedding(classes, width, options)
layer(indices)
sm.nn.embedding(indices, weight, options)
```

Looks up one learned row per index.

## Parameters

`classes` and `width` are positive integers. When omitted, `seed` uses Lua's `math.random` and `device` defaults to `"cpu"`. `options.padding_index = 0` enables zero padding. Forward takes an `int32` or `int64` tensor of IDs on the weight device. Use [sm.indices](/api/tensor/indices) to construct it.

`sm.nn.embedding(indices, weight, options)` is the functional form over a
supplied `{classes, width}` weight and optional `padding_index = 0`.
It directly lowers to `embedding_lookup` (including BF16 weight promotion),
so static-weight functional calls compose with `sm.jit`, `sm.vmap`, and ONNX
export. The three-argument form accepts `seed`, `device`, `dtype`, `padding_index`, and `weight`. `dtype` may be `"float32"`, `"float64"`, or `"bfloat16"`; a supplied weight must be a leaf tensor of that dtype of shape `{classes, width}`. The layer registers that exact tensor and preserves its gradient tracking. Device defaults to the supplied weight's device. Float64 lookup forwards, gradients, JIT, vmap, and ONNX export preserve float64; BF16 keeps FP32 gradients. Under CUDA activation-storage autocast (`activations = "bfloat16"` or `"float16"`), float32 embedding output storage casts to the activation storage dtype while the weight and its gradients remain float32.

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
