---
title: "sm.nn.Conv1d"
---

```lua
sm.nn.Conv1d(in_channels, out_channels, width, options)
sm.nn.conv1d(input, weight, bias, options)
```

Constructs a time-axis convolution with learned weights and bias.

## Parameters

Channel counts, kernel width, and stride must be positive integers. Accepted options are `stride` (default `1`), non-negative integer `padding` (default `0`), `seed`, and `device`. Other options raise an error. Padding adds zeros at both ends of the time axis. Input shape is `{batch, time, in_channels}`.

## Returns

The functional `sm.nn.conv1d` accepts supplied weight/bias tensors and
stride/padding/dilation/groups options. A [Module](/api/nn/module) returning `{batch, output_time, out_channels}`, where `output_time = max(0, 1 + floor((time + 2 * padding - width) / stride))`. The trainable FP32 weight has shape `{out_channels, width, in_channels}` and the bias has shape `{out_channels}`.
