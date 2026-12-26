---
title: "sm.nn.binary_cross_entropy_with_logits"
---

```lua
sm.nn.binary_cross_entropy_with_logits(logits, targets, options)
```

Computes binary cross-entropy for independent predictions. Pass raw logits
and floating-point target probabilities in `[0, 1]`, including `0` and `1`
for hard labels. Logits and targets must have the same shape and device.
The loss and gradients use FP32 outputs for FP32 and BF16 inputs and FP64
outputs/gradients when logits and targets are FP64 (BF16 promotes to FP32).

| Option | Behavior |
| --- | --- |
| `weight` | Scales each complete element loss. Defaults to `1`. |
| `pos_weight` | Scales the positive term, including the positive fraction of a soft target. Defaults to `1`. |
| `reduction` | `"none"` returns a tensor with the logits shape, `"sum"` returns the total, and `"mean"` divides that total by the number of elements. The default is `"mean"`. |

Weights are finite, non-negative numbers or same-device FP32, FP64, or BF16
tensors (FP64 weights with FP64 logits) that broadcast to the logits shape. For logits shaped `{batch, labels}`, use
`{batch, 1}` for per-example weights or `{labels}` for per-label weights.
Elements with zero weight still count in the mean denominator. To normalize
by weight sum, use `reduction = "none"` and do the reduction explicitly.

Logits and targets support first-order differentiation. Pass weights as
constants. Invalid shapes, dtypes, devices, and options raise an error.
Ensure tensor target and weight values satisfy the ranges above when preparing
the data. An empty input returns an empty tensor for `"none"`, zero for
`"sum"`, and NaN for `"mean"`.

```lua
local sm = require("snowmoon")
local logits = sm.tensor({ 0 }, {}, { requires_grad = true })
local targets = sm.tensor({ 0.25 }, {}, { requires_grad = true })
local loss = sm.nn.binary_cross_entropy_with_logits(logits, targets, {
    weight = 2, pos_weight = 3,
})
loss:backward()
print(("%.6f %.6f %.6f"):format(loss:get(), logits.grad:get(), targets.grad:get()))
```

```text
2.079442 0.000000 2.772589
```
