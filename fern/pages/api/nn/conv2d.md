---
title: "sm.nn.Conv2d"
---

```lua
sm.nn.Conv2d(in_channels, out_channels, kernel, options)
sm.nn.conv2d(input, weight, bias, options)
```

Constructs a channels-last spatial convolution.

## Parameters

`kernel`, `stride`, `padding`, and `dilation` accept a number or a height-width pair. Options default to `stride = 1`, `padding = 0`, `dilation = 1`, `groups = 1`, and `bias = true`. Options also accept `seed`, `device`, `dtype` (`"float32"`, `"float64"`, or `"bfloat16"`), and supplied `weight`/`bias`.

## Returns

The functional `sm.nn.conv2d` accepts supplied weight/bias tensors and
stride/padding/dilation/groups options. A [Module](/api/nn/module) mapping `{batch, height, width, in_channels}` to `{batch, output_height, output_width, out_channels}`. Each output spatial dimension uses `1 + floor((input + 2 * padding - kernel) / stride)`, clamped to zero. The trainable weight has shape `{out_channels, kernel_height, kernel_width, in_channels / groups}` and the optional bias has shape `{out_channels}`, both in the module dtype. Float64 preserves output/gradient dtype on CPU/CUDA; BF16 keeps FP32 gradients.

## Errors

Groups must divide both input and output channel counts.
