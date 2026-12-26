---
title: "Fused encoder-decoder Transformer"
---

```lua
sm.nn.Transformer(d_model, nhead, options)
```

`sm.nn.Transformer` builds a fused encoder-decoder Transformer:
`encoder` is a `TransformerEncoder` stack with a final `LayerNorm`, `decoder`
is a `TransformerDecoder` stack with a final `LayerNorm`, and calling the model
runs both in one forward pass. Inputs are always Snowmoon's batch-first
`{batch, time, d_model}` layout (there is no `batch_first = false` mode or
unbatched 2D input).

## Constructor options

| Option | Default | Behavior |
| --- | --- | --- |
| `num_encoder_layers` | `6` | Number of encoder layers in the default encoder stack. |
| `num_decoder_layers` | `6` | Number of decoder layers in the default decoder stack. |
| `dim_feedforward` | `4 * d_model` | Hidden width of each feed-forward block. |
| `dropout` | `0.1` | Dropout probability in `[0, 1)` for attention and residual branches. |
| `activation` | `"relu"` | Feed-forward activation: `"relu"`, `"gelu"`, or `"silu"`. |
| `layer_norm_eps` | `1e-5` | Positive LayerNorm epsilon used in layers and final norms. |
| `norm_first` | `false` | Pre-norm (`true`) or post-norm (`false`) encoder and decoder sublayers. |
| `bias` | `true` | Enables biases in Linear projections, feed-forward blocks, and final norms. |
| `encoder_causal` | `false` | Use causal self-attention in default encoder layers. |
| `decoder_causal` | `true` | Use causal self-attention in default decoder layers. Set `false` for PyTorch-style unmasked decoder behavior. |
| `custom_encoder` | Unset | Snowmoon module used instead of the default encoder stack and final norm. |
| `custom_decoder` | Unset | Snowmoon module used instead of the default decoder stack and final norm. |
| `seed` | Random | Deterministic integer seed for layer construction and Xavier initialization. |
| `device` | `"cpu"` | Parameter device (`"cpu"`, `"cuda"`, `"metal"`, or `"rocm"`). |
| `dtype` | `"float32"` | Parameter/activation dtype: `"float32"`, `"float64"`, or `"bfloat16"`. |

`d_model` and `nhead` must be positive integers and `d_model` must be divisible
by `nhead`. Unknown options are rejected.

Like PyTorch's `torch.nn.Transformer`, after constructing the encoder and
decoder the wrapper reinitializes every parameter with rank greater than 1
using Xavier uniform initialization (`sm.nn.init.xavier_uniform_`), including
parameters belonging to `custom_encoder` and `custom_decoder`. Rank-1
parameters (biases and LayerNorm gains) keep their constructor values. Load a
state dictionary after construction when restoring pretrained or custom
weights. With an integer `seed`, layer initialization and the Xavier reset are
deterministic.

The resulting module exposes `encoder`, `decoder`, `d_model`, `nhead`,
`norm_first`, `encoder_causal`, and `decoder_causal`. Default child state paths
use Snowmoon's one-based layer numbering, such as
`encoder.layers.1.self_attn.q_proj.weight`, `encoder.norm.weight`,
`decoder.layers.1.cross_attn.q_proj.weight`, and `decoder.norm.weight`.

## Forward calls and masks

```lua
model(src, tgt)
model(src, tgt, options)
model(src, tgt, src_mask, tgt_mask, memory_mask,
      src_key_padding_mask, tgt_key_padding_mask, memory_key_padding_mask)
```

`src` and `tgt` must be `{batch, time, d_model}` tensors with equal batch
sizes. The decoded output has shape `{batch, target_time, d_model}`. Masks use
Snowmoon's `0` allow / nonzero block convention and may be `float32`, `float64`,
or `bool` tensors on the input device; `bool` entries equal to `true` block a
position and cast to the wrapper dtype.
Unlike PyTorch's additive float masks, finite float masks are not added to
attention scores: any nonzero value blocks the position. Supported mask forms
match the Transformer layers: source and target self-attention masks accept
`{queries, keys}`, `{batch, queries, keys}`, or broadcastable
`{batch, heads, queries, keys}`; memory masks accept `{target_time, source_time}`
or batched equivalents; padding masks are `{batch, time}` with zero for valid
tokens.

The `options` table accepts:

| Option | Alias | Meaning |
| --- | --- | --- |
| `src_mask` | — | Encoder self-attention block mask. |
| `tgt_mask` | — | Decoder self-attention block mask. |
| `memory_mask` | `cross_mask` | Decoder cross-attention block mask. |
| `src_key_padding_mask` | `src_padding_mask` | Encoder key padding mask. |
| `tgt_key_padding_mask` | `tgt_padding_mask` | Decoder key padding mask. |
| `memory_key_padding_mask` | `memory_padding_mask`, `cross_padding_mask` | Decoder cross-attention key padding mask. |

Specifying the same mask through two aliases, unknown options, or combining an
options table with positional mask arguments raises an error. Positional masks
follow PyTorch's order: `src_mask`, `tgt_mask`, `memory_mask`,
`src_key_padding_mask`, `tgt_key_padding_mask`, `memory_key_padding_mask`.
PyTorch's `src_is_causal`, `tgt_is_causal`, and `memory_is_causal` forward
hints are not accepted; configure causality with `encoder_causal` /
`decoder_causal` at construction time and use `tgt_mask` for explicit masks.

Default encoder and decoder stacks receive their masks positionally. Custom
modules are invoked as:

```lua
custom_encoder(src, src_mask, src_key_padding_mask)
custom_decoder(tgt, memory, tgt_mask, memory_mask,
               tgt_key_padding_mask, memory_key_padding_mask)
```

Lua functions may ignore trailing arguments, so a custom module that only
needs `(src)` or `(tgt, memory)` continues to work. No final LayerNorm is
added around custom modules.

```lua
local sm = require("snowmoon")
local model = sm.nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 7,
})
local source = sm.randn({ 2, 3, 4 }, sm.random.generator(1))
local target = sm.randn({ 2, 4, 4 }, sm.random.generator(2))
local output = model(source, target, {
    tgt_mask = sm.zeros({ 4, 4 }),
})
assert(output:shape()[1] == 2 and output:shape()[2] == 4 and output:shape()[3] == 4)
local shape = output:shape()
print(("%d %d %d"):format(shape[1], shape[2], shape[3]))
```

```text
2 4 4
```

Dropout follows module train/eval mode. For `sm.jit` replay with nonzero
dropout, evaluate the model or use `dropout = 0`; `sm.jit` replay supports
single-call wrapper invocation with tensor inputs (constructor options and Lua
case tables such as mask option tables are not JIT arguments). See
[Transformer layers and containers](/api/nn/transformer) for layer-level
details and mask shapes.
