---
title: "sm.nn.Conv2d"
---

```lua
sm.nn.Conv2d(in_channels, out_channels, kernel, options)
sm.nn.conv2d(input, weight, bias, options)
```

Constructs a channels-last spatial convolution.

## Parameters

`kernel`, `stride`, and `padding` accept a number or a height-width pair. Options default to `stride = 1`, `padding = 0`, `groups = 1`, and `bias = true`. Options also accept `seed` and `device`.

## Returns

The functional `sm.nn.conv2d` accepts supplied weight/bias tensors and
stride/padding/dilation/groups options. A [Module](/api/nn/module) mapping `{batch, height, width, in_channels}` to `{batch, output_height, output_width, out_channels}`. Each output spatial dimension uses `1 + floor((input + 2 * padding - kernel) / stride)`, clamped to zero. The trainable FP32 weight has shape `{out_channels, kernel_height, kernel_width, in_channels / groups}`. The optional bias has shape `{out_channels}`.

## Errors

Groups must divide both input and output channel counts.
