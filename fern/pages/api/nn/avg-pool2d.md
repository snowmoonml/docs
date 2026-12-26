---
title: "sm.nn.AvgPool2d"
---

```lua
sm.nn.AvgPool2d(kernel, options)
sm.nn.avg_pool2d(input, kernel, options)
```

Constructs a channels-last spatial average pooling layer.

## Parameters

Uses the kernel, stride, padding, and `ceil_mode` rules of [MaxPool2d](/api/nn/max-pool2d). `options.count_include_pad` defaults to `true`. Set it to `false` to exclude padded positions from the denominator.

## Returns

A parameter-free Module mapping `{B, H, W, C}` to `{B, H_out, W_out, C}` with float32, float64, and bfloat16 inputs; float64 preserves output/gradient dtype and BF16 keeps FP32 gradients.
