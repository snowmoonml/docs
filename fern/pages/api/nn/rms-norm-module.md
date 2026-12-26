---
title: "sm.nn.RMSNorm"
---

```lua
sm.nn.RMSNorm(normalized_shape, options)
```

Creates a callable module that applies [`sm.nn.rms_norm`](/api/nn/rms-norm). A positive integer matches the final input dimension. A nonempty list of positive extents matches multiple trailing dimensions and normalizes them together.

| Option | Default | Behavior |
| --- | --- | --- |
| `affine` | `true` | Registers one trainable parameter named `weight`, initialized to ones with the normalized shape. Set `false` for a parameter-free module. |
| `epsilon` | `1e-5` | Positive constant added inside the square root. It must remain positive and finite in FP32. |
| `device` | `"cpu"` | Device for the weight when `affine` is enabled. |
| `dtype` | `"float32"` | Storage dtype for the weight when `affine` is enabled. Supports `"float32"`, `"float64"`, and `"bfloat16"`. |
| `weight` | Initialized to ones | Optional FP32, FP64, or BF16 leaf tensor with the normalized shape. The layer registers it directly and preserves its gradient tracking. `device` and `dtype` default to the supplied tensor's values. Requires `affine = true`. |

The forward result preserves the input shape, device, and dtype.

```lua
local sm = require("snowmoon")
local layer = sm.nn.RMSNorm(2)
local result = layer(sm.tensor({3, 4}, {1, 2}))
print(string.format("%.3f %.3f", result:get(1, 1), result:get(1, 2)))
```

```text
0.849 1.131
```
