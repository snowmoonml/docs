---
title: "sm.linspace"
---

```lua
sm.linspace(start, stop, steps, options)
```

Creates a one-dimensional tensor of `steps` evenly spaced values from `start` through `stop`, with both endpoints included.

## Parameters

`start` and `stop` are finite Lua numbers. `steps` defaults to `100` and must be a non-negative integer: zero returns an empty tensor and one returns `start`. `options` accepts `dtype` (floating, default `float32`), `device`, and boolean `requires_grad`; it may be passed as the third argument when `steps` is omitted.

## Returns

A contiguous tensor with gradient tracking when requested. The constructor is eager.
