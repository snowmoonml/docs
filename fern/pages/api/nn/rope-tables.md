---
title: "sm.nn.rope_tables"
---

```lua
sm.nn.rope_tables(length_or_positions, options)
```

Prepares coefficients for [`sm.nn.rope`](/api/nn/rope). Reuse the same tensor for query and key tensors and across layers that use the same positions, width, and frequency base.

- An integer `length_or_positions` specifies the number of tokens, starting at position `0` unless `position_offset` is supplied.
- An int32 or int64 tensor of shape `{time}` or `{batch, time}` supplies the positions directly. The coefficients follow those positions in the given order.

| Option | Default | Behavior |
| --- | --- | --- |
| `dims` | Required | Positive, even rotary width. |
| `base` | `10000` | Finite FP32 frequency base of at least 1. |
| `position_offset` | `0` for a length | Signed starting position. Omit this option when supplying a positions tensor. |
| `device` | CPU for a length, positions device for a tensor | Output device. With a positions tensor, it must match that tensor's device. |
| `dtype` | `"float32"` | Coefficient dtype: `"float32"` or `"float64"`. FP64 inputs to `sm.nn.rope` require `"float64"` tables. |
| `scaling_factor` | `1` | Legacy shorthand for linear position scaling; positive finite FP32 value. Mutually exclusive with `scaling`. |
| `scaling` | Omitted | Same validated `default` / `linear` / `yarn` table as [`sm.nn.rope`](/api/nn/rope); YaRN requires `original_max_position_embeddings` and multiplies stored coefficients by its resolved `attention_factor`. |

The returned tensor has shape `{time, dims}` or `{batch, time, dims}`. Each row contains `dims / 2` cosine values followed by `dims / 2` sine values. The same coefficients work for either pairing layout. Pass the rows for the exact token chunk being rotated. Tensor slices use one-based indices, so positions 128 and 129 correspond to rows 129 and 130 of a table starting at position zero. Scaling tables are computed in FP64 and stored in the requested dtype; they support eager construction with a length, explicit position tensors, JIT capture/replay with explicit positions, ONNX export, and gradients through the coefficients when consumed by `sm.nn.rope`.

```lua
local sm = require("snowmoon")
local q = sm.tensor({1, 0}, {1, 1, 1, 2})
local coefficients = sm.nn.rope_tables(2, { dims = 2 })
local rotated = sm.nn.rope(q, { tables = coefficients:slice(1, 2, 2) })
print(string.format("%.3f %.3f", rotated:get(1, 1, 1, 1), rotated:get(1, 1, 1, 2)))
```

```text
0.540 0.841
```
