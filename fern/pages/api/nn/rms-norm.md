---
title: "sm.nn.rms_norm"
---

```lua
sm.nn.rms_norm(input, options)
```

Divides each group of input values by `sqrt(mean(input²) + epsilon)`. If supplied, the weight scales the normalized values element by element.

| Option | Default | Behavior |
| --- | --- | --- |
| `normalized_shape` | The last input dimension | A positive integer or a nonempty list of positive extents that exactly matches the trailing input dimensions. Each group spans all those dimensions. |
| `weight` | Omitted | An optional FP32, FP64, or BF16 tensor on the input device. Its shape must equal the normalized shape. |
| `epsilon` | `1e-5` | Positive constant added inside the square root. It must remain positive and finite in FP32. Use the checkpoint's epsilon when reproducing a model. |

The input must have at least one axis and use FP32, FP64, or BF16. FP32 and FP64 statistics and weight multiplication use the input dtype; BF16 computes in FP32. The output has the same shape, device, and dtype as the input. When the input is BF16, the result rounds back to BF16 after scaling. Autograd supports both the input and weight.

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4}, {2, 2})
local by_row = sm.nn.rms_norm(x)
local jointly = sm.nn.rms_norm(x, { normalized_shape = {2, 2} })
print(string.format("%.3f %.3f", by_row:get(1, 1), jointly:get(1, 1)))
```

```text
0.632 0.365
```
