---
title: "sm.nn.ctc_loss"
---

```lua
sm.nn.ctc_loss(logits, targets, lengths, blank)
```

Computes CTC alignment loss and averages the target-length-normalized losses over the batch.

## Parameters

`logits` is FP32 with shape `{batch, time, classes}`. `targets` is a Lua array of one label sequence per sample. `lengths` is an optional array of valid frame counts, defaulting to full time. `blank` is a one-based class ID and defaults to `1`.

## Returns

A scalar Tensor on the logits device. Each sample's negative log-likelihood is divided by the greater of one and its target length. The operation differentiates logits.

## Errors

Target labels cannot include the blank ID. Each frame count must cover the labels and the extra gaps required by consecutive duplicates.
