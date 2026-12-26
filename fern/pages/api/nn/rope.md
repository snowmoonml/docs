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
| `tables` | Omitted | Token-aligned coefficients on the input device, typically prepared by [`sm.nn.rope_tables`](/api/nn/rope-tables). FP32 for FP32/BF16 inputs, FP64 for FP64 inputs. |
| `scaling_factor` | `1` | Legacy shorthand for linear position scaling: positions are divided by this positive finite FP32 value. Mutually exclusive with `scaling`. |
| `scaling` | Omitted | RoPE scaling configuration table with canonical `type` (or `rope_type` alias). See below. Mutually exclusive with `scaling_factor`. |

Pass either `positions` or `position_offset`. With `tables`, omit both position options and `base`, `scaling_factor`, and `scaling`, since the coefficients already encode them. Positions are zero-based coordinates and can be signed. For cached decoding, use the new chunk's actual starting position. The attention `query_offset` describes the alignment between queries and keys for masking.

`scaling` accepts these validated variants (matching Hugging Face Transformers v4.57.0 conventions):

- `{ type = "default" }` — no scaling (equivalent to omitting `scaling`). ABF-style adjusted base frequency is configured directly with `base` (the HF `rope_theta` field), not a separate scaling type.
- `{ type = "linear", factor = f }` — uniform linear scaling with finite FP32 `factor >= 1`; equivalent to `scaling_factor = f`.
- `{ type = "yarn", factor = f, original_max_position_embeddings = n, ... }` — YaRN inverse-frequency ramp and attention factor. `factor >= 1`; `original_max_position_embeddings` is a positive exact integer (required for the low-level rope API; the Llama config mapper falls back to `max_position_embeddings`). Optional fields: `attention_factor > 0` (default `0.1 * mscale * log(factor) + 1`, or the `mscale`/`mscale_all_dim` ratio when both are nonzero), `beta_fast` (default `32`), `beta_slow` (default `1`), `truncate` (default `true`), `mscale`, and `mscale_all_dim`. `beta_fast >= beta_slow > 0` is required.

YaRN coefficients use the piecewise frequency interpolation between extrapolated and `1/factor` interpolated inverse frequencies and multiply cosines/sines by the resolved attention factor. Computations use FP64 phase/coefficients cast to FP32. Partial rotary dimensions remain controlled by `dims`; layers that should use NoPE simply omit the rotation call (for example `no_rope_layers` in the Llama example config).

Returns a tensor with the input shape, device, and dtype. Inputs may be FP32, FP64, or BF16. Snowmoon computes table angles in FP64 and stores coefficients in FP32 by default or FP64 when `rope_tables` requests `dtype = "float64"`; FP64 inputs require FP64 tables. It applies the rotation in the working dtype before converting back to the input dtype (BF16 promotes to FP32). Channels beyond the rotated prefix pass through unchanged. The operation supports autograd, JVP, and higher-order derivatives with respect to the input.

```lua
local sm = require("snowmoon")
local q = sm.tensor({1, 0, 1, 0}, {1, 1, 2, 2})
local rotated = sm.nn.rope(q)
print(string.format("%.3f %.3f", rotated:get(1, 1, 2, 1), rotated:get(1, 1, 2, 2)))
```

```text
0.540 0.841
```
