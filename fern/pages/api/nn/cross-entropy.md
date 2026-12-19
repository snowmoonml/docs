---
title: "sm.nn.cross_entropy"
---

```lua
sm.nn.cross_entropy(logits, targets)
```

Computes mean classification cross-entropy over a nonempty batch.

## Parameters

`logits` holds raw FP32 scores with shape `{batch, classes}`. `targets` is a same-device `int32` or `int64` vector of length `batch` with IDs from `1` to `classes`. Use [sm.indices](/api/tensor/indices) to construct it.

## Returns

A scalar Tensor. Gradients flow to the logits.

## Errors

Raises on invalid shape, out-of-bounds target IDs, or a device or dtype mismatch.

## Example

```lua
local sm = require("snowmoon")
local logits = sm.tensor({0, 0, 0, 0}, {2, 2})
local targets = sm.indices({1, 2})
print(("%.6f"):format(sm.nn.cross_entropy(logits, targets):get())) -- 0.693147
```
