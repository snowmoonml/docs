---
title: "sm.nn.PixelShuffle"
---

```lua
sm.nn.PixelShuffle(upscale_factor)
sm.nn.pixel_shuffle(input, upscale_factor)
```

Rearranges channels-last `{batch, height, width, channels}` tensors by moving
channel groups into spatial positions. `channels` must be divisible by
`upscale_factor^2`; output shape is
`{batch, height * r, width * r, channels / r^2}`. Supports float32, float64,
and bfloat16, preserving autograd through reshape/permute operations.
