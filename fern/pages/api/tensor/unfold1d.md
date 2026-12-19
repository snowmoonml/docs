---
title: "sm.unfold1d"
---

```lua
sm.unfold1d(input, width, step, padding)
Tensor:unfold1d(width, step, padding)
```

Extracts time windows from a channels-last tensor.

## Parameters

`input` has shape `{batch, time, channels}`. `width` is a positive integer. `step` defaults to `1` and must be positive. `padding` defaults to `0` and is applied to both ends.

## Returns

A tensor of windows with shape `{batch, output_time, width, channels}`. Values outside the input bounds are zero.
