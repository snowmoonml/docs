---
title: "sm.nn.Attention"
---

```lua
sm.nn.Attention(width, options)
layer(input, dropout, seed)
layer(input, forward_options)
```

Constructs self-attention with learned Q, K, V and output projections. Causal masking is the default; pass `causal = false` for bidirectional encoder attention.

For already projected Q, K, and V, use [`sm.nn.scaled_dot_product_attention`](/api/nn/scaled-dot-product-attention).

## Parameters

`options.heads` and `options.context` are required. Head count must divide `width`. The other accepted options are `seed`, `device` (default CPU), boolean `bias` (default enabled), boolean `causal` (default enabled), and boolean `tiled_attention` (default off). Unknown options raise an error. Tiled attention and KV-cache decoding require causal attention; a non-causal layer rejects them. The layer exposes the resolved mode as `layer.causal`.

### Forward options

| Field | Behavior |
| --- | --- |
| `padding_mask` | FP32 tensor of shape `{batch, time}`. A nonzero entry blocks the token as both a query and a key. A zero allows it. |
| `attention_mask` | FP32 tensor of shape `{time, time}` or `{batch, time, time}`, with the query axis before the key axis. A nonzero entry blocks that pair across all heads. A two-dimensional mask applies to every batch item. |
| `dropout` | Dropout probability or a callback applied to the attention weights. Omit it for a forward without dropout. |
| `seed` | Required with a numeric dropout probability. |

The masks must share the input device. A pair stays blocked if either mask blocks it or, when `causal` is enabled, if the key is later than the query. The positional `layer(input, dropout, seed)` call also accepts a numeric probability or a callback.

## Returns

A callable [Module](/api/nn/module). The input and FP32 output have shape `{batch, time, width}` with positive batch and time and `time <= context`. With causal attention, each position sees itself and earlier positions. With `causal = false`, each position sees the full masked context. Each head uses `width / options.heads` channels.

Padded queries and queries with no visible keys produce zero output, including when the output projection has a bias. They contribute zero gradient. Mask values receive no gradients.

## Execution paths

| Path | Conditions |
| --- | --- |
| Tiled training | Set `tiled_attention = true` on an Ampere-or-newer CUDA device with head width 64. This path applies outside JIT capture while recording gradients, with numeric dropout or no dropout and no user mask. It uses BF16 internally and returns FP32. |
| Long-context inference | Selected on CUDA outside capture with `sm.no_grad`, no dropout or user mask, and a sequence length from 513 through 1,024. It uses FP32 query, key, and value storage and normalizes the score buffer in place. |
| Standard attention | Used for other causal calls, including tiled-enabled calls with a dropout callback. Eligible CUDA scores use the fused causal softmax when there is no user mask. |
| Non-causal attention | Used when `causal = false`. The visibility mask is all ones (or combines user masks), and scores use masked softmax without the causal-only fast paths. |
| Masked attention | Used when either mask is supplied. The CPU and CUDA paths apply the combined mask to the scores before normalization. |

The constructor rejects the tiled option on an unsupported device or with a head width other than 64. [Activation storage policy](/api/runtime/autocast) · [Matmul precision](/api/runtime/matmul-precision)

## Example

The third token is padding. The pairwise mask also stops the second token from attending to the first.

```lua
local sm = require("snowmoon")
local layer = sm.nn.Attention(2, { heads = 1, context = 3, seed = 17 })
local input = sm.tensor({1, 0, 0, 1, 9, 9}, {1, 3, 2})
local output = layer(input, {
    padding_mask = sm.tensor({0, 0, 1}, {1, 3}),
    attention_mask = sm.tensor({0, 0, 0, 1, 0, 0, 0, 0, 0}, {3, 3}),
})
local isolated = layer(input:slice(2, 2, 2))
assert((output:slice(2, 2, 2) - isolated):abs():max():get() < 1e-6)
assert(output:slice(2, 3, 3):abs():max():get() == 0)
print("Second token isolated and padding zeroed")
```

```text
Second token isolated and padding zeroed
```

To reuse a padding mask for cross-entropy, convert it to an include mask with `padding_mask:eq(0)` and reshape it to match the target vector. [Cross-entropy mask](/api/nn/cross-entropy)
