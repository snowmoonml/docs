---
title: "sm.nn.Conv1d"
---

```lua
sm.nn.Conv1d(in_channels, out_channels, width, options)
sm.nn.conv1d(input, weight, bias, options)
```

Constructs a time-axis convolution with learned weights and bias.

## Parameters

Channel counts, kernel width, and stride must be positive integers. Accepted options include `stride` (default `1`), non-negative integer `padding` (default `0`), `dilation`, `groups`, `bias`, `seed`, `device`, `dtype`, and supplied `weight`/`bias`. `dtype` accepts `"float32"` (default), `"float64"`, or `"bfloat16"`. Padding adds zeros at both ends of the time axis. Input shape is `{batch, time, in_channels}`; float64 preserves output/gradient dtype, and BF16 promotes to FP32 with FP32 gradients.

## Returns

The functional `sm.nn.conv1d` accepts supplied weight/bias tensors and
stride/padding/dilation/groups options. A [Module](/api/nn/module) returning `{batch, output_time, out_channels}`, where `output_time = max(0, 1 + floor((time + 2 * padding - width) / stride))`. The trainable weight has shape `{out_channels, width, in_channels / groups}` and the bias has shape `{out_channels}`, both in the module dtype.
