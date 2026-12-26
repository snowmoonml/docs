---
title: "LP pooling"
---

```lua
sm.nn.LPPool1d(norm_type, kernel, options)
sm.nn.LPPool2d(norm_type, kernel, options)
sm.nn.LPPool3d(norm_type, kernel, options)
sm.nn.lp_pool1d(input, norm_type, kernel, options)
sm.nn.lp_pool2d(input, norm_type, kernel, options)
sm.nn.lp_pool3d(input, norm_type, kernel, options)
sm.nn.functional.lp_pool1d(input, norm_type, kernel, options)
sm.nn.functional.lp_pool2d(input, norm_type, kernel, options)
sm.nn.functional.lp_pool3d(input, norm_type, kernel, options)
```

Power-average pooling over channels-last batched tensors: `{batch, time,
channels}` for 1D, `{batch, height, width, channels}` for 2D, and
`{batch, depth, height, width, channels}` for 3D. For each window of size area
`A`, the output is `sign(avg(x^p)) * relu(abs(avg(x^p))) * A` raised to
`1 / p`; `p = 1` is sum pooling, `p = +inf` is max pooling of `abs(x)`, and
`p = -inf` is min pooling of `abs(x)` (following PyTorch `LPPool1d/2d/3d`).
`norm_type` must be a non-zero finite number or `+/-inf`. `kernel` accepts a
positive integer or spatial pair/triple, and `options.stride` defaults to the
kernel. `options.ceil_mode` (default `false`) is supported across 1D/2D/3D and
passed to the underlying pooling primitives. Inputs may be FP32, FP64, or
BF16 (BF16 computes in FP32 and casts back; FP64 preserves output and gradient
dtype); autograd flows through the differentiable pooling composition. Under
`sm.autocast({ activations = ... })`, eligible CUDA FP32 outputs are cast to the
selected activation storage dtype while backward gradients stay FP32. Constructors are parameter-free modules, and the
functional forms share the same validation.
