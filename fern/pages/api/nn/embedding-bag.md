---
title: "sm.nn.EmbeddingBag"
---

```lua
local layer = sm.nn.EmbeddingBag(classes, width, options)
local output = layer(ids, offsets, per_sample_weights)
sm.nn.embedding_bag(weight, ids, offsets, options)
```

Pools a table of embeddings into one row per bag. Each bag can have a
different number of IDs.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `classes`, `width` | Positive integers specifying the embedding table shape. |
| `options.mode` | `"mean"` by default. Use `"sum"` for sum pooling. |
| `options.padding_index` | Set to 0 to skip zero IDs in both the output and gradients. They are excluded from the mean denominator. |
| `options.seed`, `options.device` | Initialize the embedding table reproducibly and choose its device. |
| `options.dtype` | `"float32"` (default), `"float64"`, or `"bfloat16"` for generated parameters. |
| `options.weight` | Supply an existing leaf tensor of shape `{classes, width}` matching the table dtype with its current gradient setting. |
| `ids` | Flat `int32` or `int64` tensor containing one-based embedding row IDs. |
| `offsets` | Flat `int32` or `int64` tensor with one zero-based start per bag and a final boundary equal to the number of IDs. |
| `per_sample_weights` | Optional flat tensor with one scalar per ID; its dtype must match the table dtype. Available in sum mode. |

Offsets must be nondecreasing, start at 0, and end at the number of IDs.
For a batch with zero bags, pass empty IDs and offsets `{ 0 }`.

## Returns

A tensor of shape `{number_of_bags, width}` in the table dtype (FP32 by
default; float64 preserves output/gradient dtype, BF16 keeps FP32 gradients;
under CUDA activation-storage autocast, float32 output storage casts to the
activation storage dtype while weights and gradients remain float32).
Empty bags and bags containing only padding return zero vectors. Repeated IDs
contribute once per occurrence. Backward returns a dense table gradient and can
also differentiate the per-sample weights.

```lua
local pool = sm.nn.EmbeddingBag(100, 8, { mode = "sum", seed = 17 })
local pooled = pool(sm.indices({ 3, 7, 7 }), sm.indices({ 0, 2, 2, 3 }))
pooled:sum():backward()
```

## Functional operator

`sm.nn.embedding_bag(weight, ids, offsets, options)` accepts a caller-owned
FP32 or FP64 table. Use `options.mode`, `options.padding_index`, and
`options.per_sample_weights` for the same pooling options. CPU, CUDA, JIT,
JVP/higher-order, vmap, and ONNX export are supported. Pass weights, IDs, and
offsets as tensor arguments when tracing.
