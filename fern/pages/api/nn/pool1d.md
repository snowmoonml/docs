---
title: "sm.nn.MaxPool1d"
---

```lua
sm.nn.MaxPool1d(kernel, options)
sm.nn.AvgPool1d(kernel, options)
sm.nn.AdaptiveMaxPool1d(output_size)
sm.nn.AdaptiveAvgPool1d(output_size)
sm.nn.max_pool1d(input, kernel, options)
sm.nn.avg_pool1d(input, kernel, options)
sm.nn.adaptive_max_pool1d(input, output_size)
sm.nn.adaptive_avg_pool1d(input, output_size)
```

One-dimensional pooling for channels-last `{batch, time, channels}` tensors.
Kernel, stride, padding, and dilation are positive exact integers (padding may
be zero). Pooling options include `stride`, `padding`, `ceil_mode`; max pooling
also accepts `dilation`, while average pooling accepts `count_include_pad` and
`divisor_override`. Adaptive pooling accepts a positive output length or a
one-element array and supports float32, float64, and bfloat16 with gradients.


The functional forms construct and apply the matching pooling module with the
same validation and dtype/gradient behavior. Under
`sm.autocast({ activations = ... })`, eligible CUDA FP32 outputs are cast to the
selected activation storage dtype while backward gradients stay FP32.
