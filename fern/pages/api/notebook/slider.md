---
title: "snowmoon.slider"
---

```lua
snowmoon.slider(label, low, high, step, initial)
```

Creates or updates the slider identified by a unique label in the session.

## Parameters

The label is 1–120 bytes. Use finite bounds with `high > low`, a positive step no greater than the range, and a finite initial value.

## Returns

A Slider with [get](/api/notebook/slider-get) and [set](/api/notebook/slider-set). Rerunning the same label preserves its current value subject to the updated bounds.
