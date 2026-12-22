---
title: "sm.nn.cross_entropy"
---

```lua
sm.nn.cross_entropy(logits, targets, options)
```

Computes classification cross-entropy over a nonempty batch. The default is the mean over all targets.

## Parameters

`logits` holds raw FP32 scores with shape `{batch, classes}`. Pass the model scores directly. This function computes the log normalization internally. `targets` is a same-device `int32` or `int64` vector of length `batch` with IDs from `1` to `classes`. Use [sm.indices](/api/tensor/indices) to construct it.

| Option | Behavior |
| --- | --- |
| `ignore_index` | An exact signed integer label to exclude, such as `0` for padding. It may lie outside the class range. |
| `mask` | A same-device FP32 tensor of shape `{batch}`. Nonzero entries include the corresponding target. The mask receives no gradient. |
| `reduction` | `"mean"` divides the total by the number of included targets. `"sum"` returns their total. `"none"` returns one loss per target. The default is `"mean"`. |

If both filters are supplied, a target contributes only when its mask entry is nonzero and its ID differs from `ignore_index`. Included rows still normalize across every class.

## Returns

A scalar FP32 tensor, or an FP32 vector of shape `{batch}` for `"none"`. Excluded rows have zero loss and zero logits gradient. If all rows are excluded, both `"mean"` and `"sum"` return a differentiable zero. Skip the optimizer step when the entire update has no contributing targets if you want parameters and optimizer state to stay unchanged.

## Errors

Raises on an invalid shape, option, device, or dtype, or on an out-of-bounds ID in an included row.

## Example

```lua
local sm = require("snowmoon")
local logits = sm.tensor({0, 0, 3, 1, 1, 3}, {3, 2})
local targets = sm.indices({1, 0, 2})
local mask = sm.tensor({1, 1, 0})
local losses = sm.nn.cross_entropy(logits, targets, {
    ignore_index = 0,
    mask = mask,
    reduction = "none",
})
print(("%.6f %g %g"):format(losses:get(1), losses:get(2), losses:get(3)))
```

```text
0.693147 0 0
```
