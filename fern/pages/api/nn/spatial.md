---
title: "Volumetric convolution, learned upsampling, and spatial pooling"
---

```lua
sm.nn.Conv3d(in_channels, out_channels, kernel, options)
sm.nn.ConvTranspose1d(in_channels, out_channels, kernel, options)
sm.nn.ConvTranspose2d(in_channels, out_channels, kernel, options)
sm.nn.ConvTranspose3d(in_channels, out_channels, kernel, options)
sm.nn.Unfold1d(kernel_size, options)
sm.nn.Fold1d(output_time, kernel_size, options)
sm.nn.Unfold2d(kernel_size, options)
sm.nn.Fold2d(output_size, kernel_size, options)
sm.nn.Unfold3d(kernel_size, options)
sm.nn.Fold3d(output_size, kernel_size, options)
sm.nn.Unfold(kernel_size, options)
sm.nn.Fold(output_size, kernel_size, options)
sm.nn.conv3d(input, weight, bias, options)
sm.nn.conv_transpose1d(input, weight, bias, options)
sm.nn.conv_transpose2d(input, weight, bias, options)
sm.nn.conv_transpose3d(input, weight, bias, options)
sm.nn.unfold1d(input, kernel_size, options)
sm.nn.fold1d(input, output_time, kernel_size, options)
sm.nn.unfold2d(input, kernel_size, options)
sm.nn.fold2d(input, output_size, kernel_size, options)
sm.nn.unfold3d(input, kernel_size, options)
sm.nn.fold3d(input, output_size, kernel_size, options)
sm.nn.unfold(input, kernel_size, options)
sm.nn.fold(input, output_size, kernel_size, options)
sm.nn.MaxPool3d(kernel, options)
sm.nn.AvgPool3d(kernel, options)
sm.nn.AdaptiveMaxPool2d(output_size)
sm.nn.AdaptiveAvgPool2d(output_size)
sm.nn.AdaptiveMaxPool3d(output_size)
sm.nn.AdaptiveAvgPool3d(output_size)
sm.nn.resize2d(input, size, options)
sm.nn.interpolate(input, size, options)
sm.nn.upsample(input, size, options)
sm.nn.Upsample(size, options)
sm.nn.max_pool3d(input, kernel, options)
sm.nn.avg_pool3d(input, kernel, options)
sm.nn.adaptive_max_pool2d(input, output_size)
sm.nn.adaptive_avg_pool2d(input, output_size)
sm.nn.adaptive_max_pool3d(input, output_size)
sm.nn.adaptive_avg_pool3d(input, output_size)
```

Functional convolution helpers accept supplied weight/bias tensors and
stride/padding/dilation/groups (plus output_padding for transposed forms).
Snowmoon uses batched channels-last layouts. Conv3d and 3D pooling take
`{batch, depth, height, width, channels}`. ConvTranspose1d takes
`{batch, time, channels}`, ConvTranspose2d takes
`{batch, height, width, channels}`, and ConvTranspose3d takes
`{batch, depth, height, width, channels}`.

- Convolution and transposed-convolution options include `stride`, `padding`,
  `dilation`, `groups`, `bias`, `seed`, `device`, `dtype` (`"float32"`,
  `"float64"`, or `"bfloat16"`), and supplied `weight`/`bias`. Spatial settings
  accept an integer or one entry per spatial axis. Groups must divide both
  channel counts. Float64 preserves output/gradient dtype on CPU/CUDA; BF16
  keeps FP32 gradients.
- Transposed convolution also accepts `output_padding`. A layer call can
  specify an `output_size` within the range allowed by stride.
- Pooling defaults to stride equal to the kernel. Use `ceil_mode` to
  include a final partial window. Max pooling accepts dilation and routes
  gradients to the first maximum. Average pooling accepts
  `count_include_pad` and `divisor_override`. Pooling supports float32,
  float64, and bfloat16 inputs; float64 preserves output/gradient dtype and
  CPU/CUDA parity, while BF16 keeps FP32 gradients. Forward-mode JVP and
  higher-order reverse-mode derivatives are supported for `pool3d` and
  adaptive pooling (max and average, including ceil-mode windows), and ceil-mode
  average `pool2d` uses separable window/divisor matrices for higher-order
  adjoints. Under `sm.autocast({ activations = ... })`, eligible CUDA FP32
  pooling outputs are cast to the selected activation storage dtype while
  backward gradients stay FP32.
- Adaptive pooling takes a scalar or a spatial size table. Omit an axis
  in the table to preserve that extent. Backward adds gradients from
  every pooling bin containing the input.
- `sm.nn.Upsample(size, options)` constructs a callable module wrapping
  `resize2d` with validated `{height, width}` output size, `mode`, and
  `align_corners` settings.
- `resize2d` takes a channels-last image or batch and a `{height, width}` pair.
  The default is `mode = "bilinear"` with `align_corners = false`. Use
  `mode = "nearest"` for nearest-neighbor sampling. Bilinear interpolation
  accepts `float32`, `float64`, and `bfloat16` inputs, preserving float64
  output/gradient dtype and composing with `sm.jit`, `sm.vmap`, and ONNX
  export. Floating inputs support gradients. Under
  `sm.autocast({ activations = ... })`, eligible CUDA FP32 `resize2d` outputs
  are cast to the selected activation storage dtype.

See the [engine guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#learned-upsampling)
for output shapes and resize coordinate conventions.


Functional pooling helpers construct and apply the matching pooling modules
with identical option validation, dtype handling, and gradients.
`sm.nn.interpolate` and `sm.nn.upsample` are functional aliases of
`sm.nn.resize2d`.


`Unfold2d` extracts channels-last patches of shape
`{batch, out_h, out_w, kernel_h, kernel_w, channels}` using `stride`,
`padding`, and `dilation`. `Fold2d` reconstructs
`{batch, height, width, channels}` from patches and overlapping windows;
the functional forms `sm.nn.unfold2d` and `sm.nn.fold2d` apply the matching
module with the same validation and autograd behavior. `Unfold1d` extracts
`{batch, windows, kernel, channels}` from `{batch, time, channels}` and
`Fold1d` reconstructs `{batch, time, channels}`; `Unfold3d` extracts
`{batch, out_d, out_h, out_w, kd, kh, kw, channels}` from
`{batch, depth, height, width, channels}` and `Fold3d` reconstructs the
5D channels-last volume. All 1D/2D/3D modules and their functional wrappers
accept `stride`, `padding`, and `dilation`, preserve autograd, and support
float64 inputs/outputs/gradients on CPU and CUDA.

Functional `sm.nn.unfold1d`/`fold1d`/`unfold2d`/`fold2d`/`unfold3d`/`fold3d`
forms lower directly to their primitives and compose with `sm.jit`, `sm.vmap`, and ONNX export.
