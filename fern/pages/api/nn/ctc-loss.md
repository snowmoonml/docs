---
title: "sm.nn.ctc_loss"
---

```lua
sm.nn.ctc_loss(logits, targets, lengths, blank)
```

Computes CTC alignment loss and averages the target-length-normalized losses over the batch.

## Parameters

`logits` contains raw FP32 scores of shape `{batch, time, classes}`. The loss normalizes the scores across classes internally. `targets` is a Lua array of one label sequence per sample. `lengths` is an optional array of valid frame counts, defaulting to full time. `blank` is a one-based class ID and defaults to `1`.

## Returns

A scalar Tensor on the logits device. Each sample's negative log-likelihood is divided by the greater of one and its target length. The operation differentiates logits.

## CPU and CUDA execution

| Logits device and configuration | Alignment |
| --- | --- |
| CPU | Alignment and its gradients run on the CPU. |
| CUDA, default | The logits are copied to the CPU for alignment. The scalar loss and the logits gradient return to CUDA. |
| CUDA with `SNOWMOON_CTC_CUDA=1` | Alignment runs on the GPU for batches up to 65,535 samples. Larger batches use the CPU path. Set the variable before loading Snowmoon. |

The loss stays on the logits device in every case. Greedy decoding uses the CPU. [CTC decoding](/api/nn/ctc-decode)

## Errors

Target labels cannot include the blank ID. Each frame count must cover the labels and the extra gaps required by consecutive duplicates.
