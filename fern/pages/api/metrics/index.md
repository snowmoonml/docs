---
title: "sm.metrics.accuracy and sm.metrics.iou"
---

```lua
sm.metrics.accuracy(options)
sm.metrics.iou(options)
Metric:update(predictions, targets, options)
Metric:compute()
Metric:reset()
```

Each constructor returns an accumulator. `update` merges a batch's counts into the accumulator. `compute` reads the result, and `reset` clears the counts. Ratings are fractions in `[0, 1]`.

## Constructor options

| Option | Behavior |
| --- | --- |
| `top_k` | Accuracy only. Defaults to `1`. Higher values require logits. |
| `num_classes` | Required for IoU and for accuracy with integer predictions. Accuracy otherwise infers it from the first logits batch. |
| `axis` | One-based class axis for logits. Defaults to the last axis. |
| `ignore_index` | Optional integer target ID to exclude. |
| `average` | IoU only. `"macro"` averages over classes with a nonempty union, `"micro"` pools intersections and unions, and `"none"` returns a Lua list in class order. Absent classes have value zero in that list. |

Pass FP32 or BF16 logits, or integer predictions the same shape as the integer `targets`. IDs are one-based. For logits, the target shape excludes the class axis. CPU and CUDA batches are supported. Tensors within an update must share the same device. `update` accepts a target-shaped bool or FP32 `mask`. Nonzero entries contribute. Empty metrics return zero, or a list of zeros for per-class IoU. A CUDA update reads back counts to update the Lua accumulator.

```lua
local sm = require("snowmoon")
local accuracy = sm.metrics.accuracy{ top_k = 2 }
accuracy:update(sm.tensor({ 3, 2, 1 }), sm.indices({ 2 }, {}))
accuracy:update(sm.tensor({ 3, 2, 1 }), sm.indices({ 3 }, {}))
print(accuracy:compute())
```

```text
0.5
```
