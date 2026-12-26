---
title: "Transformer layers and containers"
---

```lua
sm.nn.TransformerEncoderLayer(d_model, nhead, options)
sm.nn.TransformerEncoder(layer, num_layers, options)
sm.nn.TransformerDecoderLayer(d_model, nhead, options)
sm.nn.TransformerDecoder(layer, num_layers, options)
```

These modules use Snowmoon's batch-first convention: sequence tensors have shape
`{batch, time, d_model}`. Masks follow the engine convention of `0` allowing a
position and any nonzero value blocking it. Masks may be `float32`, `float64`,
or `bool` tensors on the input device; bool masks cast to the layer dtype.

## Constructor options

| Option | Default | Behavior |
| --- | --- | --- |
| `dim_feedforward` | `4 * d_model` | Hidden width of the position-wise feed-forward network. |
| `dropout` | `0.1` | Probability in `[0, 1)` applied to attention weights, residual branches, and feed-forward output. |
| `activation` | `"relu"` | Feed-forward nonlinearity: `"relu"`, `"gelu"`, or `"silu"`. |
| `norm_first` | `false` | When true, normalize before each sublayer (pre-norm); otherwise normalize after residuals (post-norm). |
| `layer_norm_eps` | `1e-5` | Positive LayerNorm epsilon. |
| `causal` | Encoder `false`, decoder `true` | Whether self-attention uses a causal lower-triangular mask. |
| `bias` | `true` | Enables Linear biases in projections and feed-forward layers. |
| `seed` | Random | Seed for deterministic weight and dropout-generator initialization. |
| `device` | `"cpu"` | Parameter device (`"cpu"`, `"cuda"`, `"metal"`, or `"rocm"`). |
| `dtype` | `"float32"` | Parameter/activation dtype: `"float32"`, `"float64"`, or `"bfloat16"`. Float64 preserves output and gradient dtype; BF16 keeps FP32 parameter gradients. |

`d_model` must be divisible by `nhead`. Each layer exposes `self_attn`, `linear1`,
`dropout`, `activation`, `linear2`, `norm1`, `norm2`, and `dropout1`/`dropout2`
children; decoder layers also expose `cross_attn`, `norm3`, and `dropout3`.
Attention children contain `q_proj`, `k_proj`, `v_proj`, `out_proj`, and an
optional `dropout` child when `dropout > 0`. Unknown options are rejected.

## Masks and forward calls

```lua
layer(input, mask, padding_mask)
layer(input, { mask = mask, padding_mask = padding_mask })

decoder_layer(target, memory, self_mask, memory_mask, self_padding_mask, memory_padding_mask)
decoder_layer(target, memory, {
    self_mask = self_mask, memory_mask = memory_mask,
    padding_mask = self_padding_mask, memory_padding_mask = memory_padding_mask,
})
```

Encoder attention masks accept `{time, time}`, `{batch, time, time}`, or
broadcastable `{batch, heads, time, time}` tensors. Decoder self-attention
masks use `{target_time, target_time}` or the batched equivalents; memory
(cross-attention) masks use `{target_time, memory_time}` or batched
equivalents. Padding masks are `{batch, time}` tensors where zero marks a valid
token and a nonzero entry marks a padded token; padded tokens are blocked as
keys. Mask values receive no gradients, and fully blocked query rows produce
zero attention output.

Encoder forward options accept `mask`/`src_mask` and
`padding_mask`/`src_key_padding_mask`. Decoder options accept
`self_mask`/`mask`/`tgt_mask`, `memory_mask`/`cross_mask`,
`self_padding_mask`/`padding_mask`/`tgt_key_padding_mask`, and
`memory_padding_mask`/`memory_key_padding_mask`/`cross_padding_mask`.
Specifying an option through more than one alias raises an error.

The decoder layer applies causal masking to self-attention by default; pass
`causal = false` to disable it or supply an explicit `self_mask`. Cross-attention
is always bidirectional and sees the memory sequence through `memory_mask` and
`memory_padding_mask`. Encoder layers are bidirectional by default and accept
`causal = true` when a causal stack is needed.

## Containers

`TransformerEncoder(layer, num_layers, options)` and
`TransformerDecoder(layer, num_layers, options)` clone the supplied template
layer `num_layers` times, copying its initial parameter values into each
independently owned layer and registering them under the `layers` ModuleList
with state paths such as `layers.1.self_attn.q_proj.weight`. Pass a factory
function instead of a template layer to initialize layers independently:
`function(index) return sm.nn.TransformerEncoderLayer(...) end`.

`options.norm` (or a module passed as the third argument) registers an optional
output normalization layer applied after the final layer. Passing no options or
`{ norm = nil }` omits it. Containers accept the same mask forms and options
as their layer type and expose the same forward combination. The encoder
container takes `(input, masks_or_options)`; the decoder container takes
`(target, memory, masks_or_options)`.

## Example

```lua
local sm = require("snowmoon")
local nn = sm.nn
local layer = nn.TransformerEncoderLayer(8, 2, { seed = 17, dropout = 0 })
local encoder = nn.TransformerEncoder(layer, 2, { norm = nn.LayerNorm(8) })
local input = sm.randn({ 2, 5, 8 }, sm.random.generator(1))
local hidden = encoder(input)
assert(hidden:shape()[1] == 2 and hidden:shape()[2] == 5 and hidden:shape()[3] == 8)

local decoder_layer = nn.TransformerDecoderLayer(8, 2, { seed = 18, dropout = 0 })
local decoder = nn.TransformerDecoder(decoder_layer, 2)
local target = sm.randn({ 2, 4, 8 }, sm.random.generator(2))
local decoded = decoder(target, hidden)
assert(decoded:shape()[1] == 2 and decoded:shape()[2] == 4 and decoded:shape()[3] == 8)
```

Dropout modules advance their own generators in training mode. For `sm.jit`
replay with nonzero dropout, evaluate the layer or set `dropout = 0`; compiled
layers with dropout disabled or in eval mode replay masked forward passes,
including padded and pairwise masks. See
[Attention](/api/nn/attention) and [LoRA adapters](/api/nn/lora) for related
building blocks.
