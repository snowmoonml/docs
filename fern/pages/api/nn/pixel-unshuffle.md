---
title: "sm.nn.PixelUnshuffle"
---

```lua
sm.nn.PixelUnshuffle(downscale_factor)
sm.nn.pixel_unshuffle(input, downscale_factor)
```

Inverse of PixelShuffle for channels-last `{batch, height, width, channels}`
tensors. Height and width must be divisible by `downscale_factor`; output shape
is `{batch, height / r, width / r, channels * r^2}`. Supports float32, float64,
and bfloat16 with gradient preservation.
