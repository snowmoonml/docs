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

`options.heads` and `options.context` are required. Head count must divide `width`. The other accepted options are `seed`, `device` (default CPU), `dtype` (`"float32"`, `"float64"`, or `"bfloat16"`; default `"float32"`), boolean `bias` (default enabled), boolean `causal` (default enabled), boolean `tiled_attention` (default off), positive exact integer `window_size` (causal sliding window width including self), and non-negative exact integer `sink_tokens` (requires `window_size`; retains the first sink positions in addition to the window). Unknown options raise an error. Tiled attention and KV-cache decoding require causal attention; a non-causal layer rejects them. Sliding-window/sink layers require causal attention and cannot enable `tiled_attention`. The layer exposes `layer.causal`, `layer.window_size`, and `layer.sink_tokens`.

### Forward options

| Field | Behavior |
| --- | --- |
| `padding_mask` | FP32 or FP64 tensor of shape `{batch, time}` (matching the layer dtype). A nonzero entry blocks the token as both a query and a key. A zero allows it. With a KV cache, pass the prefix mask shaped `{batch, offset + time}`, where `offset = cache:length()`. |
| `attention_mask` | FP32 or FP64 tensor of shape `{time, time}` or `{batch, time, time}` (matching the layer dtype), with the query axis before the key axis. A nonzero entry blocks that pair across all heads. A two-dimensional mask applies to every batch item. With a KV cache, shape it as `{time, offset + time}` or `{batch, time, offset + time}` for the current query rows against all cached keys. |
| `dropout` | Dropout probability or a callback applied to the attention weights. Omit it for a forward without dropout. |
| `seed` | Required with a numeric dropout probability. |
| `cache` | A `sm.nn.KVCache` for causal cached chunks. Requires zero dropout and no seed; call inside `sm.no_grad`. |

The masks must share the input device. A pair stays blocked if either mask blocks it or, when `causal` is enabled, if the key is later than the query. The positional `layer(input, dropout, seed)` call also accepts a numeric probability or a callback. Cached calls apply the same causal rule across the cached prefix and the current chunk; masked cached chunks match uncached masked attention.

## Returns

A callable [Module](/api/nn/module). The input and output have shape `{batch, time, width}` with positive batch and time and `time <= context`, preserving FP32/FP64/BF16 dtype (BF16 keeps FP32 gradients). With causal attention, each position sees itself and earlier positions. With `causal = false`, each position sees the full masked context. Each head uses `width / options.heads` channels.

Padded queries and queries with no visible keys produce zero output, including when the output projection has a bias. They contribute zero gradient. Mask values receive no gradients.

## Execution paths

| Path | Conditions |
| --- | --- |
| Tiled training | Set `tiled_attention = true` (FP32 only) on an Ampere-or-newer CUDA device with head width 64. This path applies outside JIT capture while recording gradients, with numeric dropout or no dropout and no user mask. It uses BF16 internally and returns FP32. |
| Long-context inference | Selected on CUDA outside capture with `sm.no_grad`, no dropout or user mask, and a sequence length from 513 through 1,024. It uses FP32 query, key, and value storage and normalizes the score buffer in place. |
| Standard attention | Used for other causal calls, including tiled-enabled calls with a dropout callback. Eligible CUDA scores use the fused causal softmax when there is no user mask. |
| Non-causal attention | Used when `causal = false`. The visibility mask is all ones (or combines user masks), and scores use masked softmax without the causal-only fast paths. |
| Masked attention | Used when either mask is supplied. The CPU and CUDA paths apply the combined mask to the scores before normalization. |
| Cached masked attention | Used when `cache` is combined with `padding_mask`, `attention_mask`, or sliding-window/sink options on a dense cache. The current chunk's padded values are zeroed before projection, padded keys stay blocked across cached positions, and inactive query rows zero their output after the value projection. Sliding-window/sink visibility is evaluated against the full retained cache prefix. A compact `KVCache` with `window_size`/`sink_tokens` retention supports the same scope options (requiring matching or smaller retention) but currently requires `padding_mask` and `attention_mask` to be omitted. |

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
