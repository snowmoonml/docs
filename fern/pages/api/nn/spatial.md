---
title: "Volumetric convolution, learned upsampling, and spatial pooling"
---

```lua
sm.nn.Conv3d(in_channels, out_channels, kernel, options)
sm.nn.ConvTranspose1d(in_channels, out_channels, kernel, options)
sm.nn.ConvTranspose2d(in_channels, out_channels, kernel, options)
sm.nn.MaxPool3d(kernel, options)
sm.nn.AvgPool3d(kernel, options)
sm.nn.AdaptiveMaxPool2d(output_size)
sm.nn.AdaptiveAvgPool2d(output_size)
sm.nn.AdaptiveMaxPool3d(output_size)
sm.nn.AdaptiveAvgPool3d(output_size)
sm.nn.resize2d(input, size, options)
```

Snowmoon uses batched channels-last layouts. Conv3d and 3D pooling take
`{batch, depth, height, width, channels}`. ConvTranspose1d takes
`{batch, time, channels}` and ConvTranspose2d takes
`{batch, height, width, channels}`.

- Convolution options include `stride`, `padding`, `dilation`, `groups`,
  `bias`, `seed`, and `device`. Spatial settings accept an integer or
  one entry per spatial axis. Groups must divide both channel counts.
- Transposed convolution also accepts `output_padding`. A layer call can
  specify an `output_size` within the range allowed by stride.
- Pooling defaults to stride equal to the kernel. Use `ceil_mode` to
  include a final partial window. Max pooling accepts dilation and routes
  gradients to the first maximum. Average pooling accepts
  `count_include_pad` and `divisor_override`.
- Adaptive pooling takes a scalar or a spatial size table. Omit an axis
  in the table to preserve that extent. Backward adds gradients from
  every pooling bin containing the input.
- `resize2d` takes a channels-last image or batch and a `{height, width}` pair.
  The default is `mode = "bilinear"` with `align_corners = false`. Use
  `mode = "nearest"` for nearest-neighbor sampling. Floating inputs support gradients.

See the [engine guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#learned-upsampling)
for output shapes and resize coordinate conventions.
