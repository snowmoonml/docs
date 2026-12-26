---
title: "sm.nn.MaxPool2d"
---

```lua
sm.nn.MaxPool2d(kernel, options)
sm.nn.max_pool2d(input, kernel, options)
```

Constructs a channels-last spatial maximum pooling layer.

## Parameters

`kernel`, `options.stride` and `options.padding` accept a number or a height-width pair. Stride defaults to the kernel size. Padding defaults to zero and cannot exceed half the kernel on either axis. `options.ceil_mode` (default `false`) uses ceiling output-size rounding; clipped windows still use only in-bounds values for max pooling and `count_include_pad` denominator rules for average pooling, matching PyTorch.

## Returns

A parameter-free Module mapping `{B, H, W, C}` to `{B, H_out, W_out, C}`. It accepts float32, float64, and bfloat16 inputs (float64 preserves output/gradient dtype; BF16 keeps FP32 gradients). When values tie, backward routes the gradient to the first selected maximum in the window. Forward-mode JVP and higher-order reverse-mode derivatives are supported for max and average `pool2d`, including ceil-mode windows; max pooling JVP gathers input tangents at the saved winners. Under `sm.autocast({ activations = ... })`, eligible CUDA FP32 outputs are cast to the selected activation storage dtype while backward gradients stay FP32.
