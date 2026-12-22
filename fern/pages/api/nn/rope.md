---
title: "sm.nn.rope"
---

```lua
sm.nn.rope(input, options)
```

Applies one-dimensional rotary position embeddings to a tensor with shape `{batch, heads, time, depth}`. Apply it to queries and keys before [scaled dot-product attention](/api/nn/scaled-dot-product-attention).

| Option | Default | Behavior |
| --- | --- | --- |
| `dims` | Head depth or the width of `tables` | Positive, even number of leading channels to rotate. It must fit the head depth. |
| `layout` | `"half_split"` | Pairs the two halves of the rotated prefix. `"interleaved"` pairs adjacent channels. Match the pairing to the pretrained weights. |
| `base` | `10000` | Finite FP32 frequency base of at least 1. |
| `position_offset` | `0` | Signed integer position of the first token. Each subsequent token advances by one. |
| `positions` | Omitted | Int32 or int64 token positions on the input device. Shape `{time}` shares positions across the batch. Shape `{batch, time}` supplies positions per example. |
| `tables` | Omitted | Token-aligned FP32 coefficients on the input device, typically prepared by [`sm.nn.rope_tables`](/api/nn/rope-tables). |

Pass either `positions` or `position_offset`. With `tables`, omit both position options and `base`, since the coefficients already encode them. Positions are zero-based coordinates and can be signed. For cached decoding, use the new chunk’s actual starting position. The attention `query_offset` describes the alignment between queries and keys for masking.

Returns a tensor with the input shape, device, and dtype. Inputs may be FP32 or BF16. Snowmoon computes table angles in FP64 and stores coefficients in FP32. It applies the rotation in FP32 before converting back to the input dtype. Channels beyond the rotated prefix pass through unchanged. The operation supports autograd with respect to the input.

```lua
local sm = require("snowmoon")
local q = sm.tensor({1, 0, 1, 0}, {1, 1, 2, 2})
local rotated = sm.nn.rope(q)
print(string.format("%.3f %.3f", rotated:get(1, 1, 2, 1), rotated:get(1, 1, 2, 2)))
```

```text
0.540 0.841
```
