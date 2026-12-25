---
title: "sm.nn.MaxPool2d"
---

```lua
sm.nn.MaxPool2d(kernel, options)
sm.nn.max_pool2d(input, kernel, options)
```

Constructs a channels-last spatial maximum pooling layer.

## Parameters

`kernel`, `options.stride` and `options.padding` accept a number or a height-width pair. Stride defaults to the kernel size. Padding defaults to zero and cannot exceed half the kernel on either axis.

## Returns

A parameter-free Module mapping `{B, H, W, C}` to `{B, H_out, W_out, C}`. When values tie, backward routes the gradient to the first selected maximum in the window.
