---
title: "sm.nn.Conv1d"
---

```lua
sm.nn.Conv1d(in_channels, out_channels, width, options)
```

Constructs a time-axis convolution with learned weights and bias.

## Parameters

Channel counts and kernel width must be positive integers. Options include `stride` (default `1`), `padding` (default `0`), `seed`, and `device`. Input shape is `{batch, time, in_channels}`.

## Returns

A Module returning `{batch, output_time, out_channels}`, where `output_time = max(0, 1 + floor((time + 2 * padding - width) / stride))`.
