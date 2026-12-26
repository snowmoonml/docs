---
title: "sm.linspace"
---

```lua
sm.linspace(start, stop, steps, options)
sm.geomspace(start, stop, steps, options)
```

Creates a one-dimensional tensor of `steps` evenly spaced values from `start` through `stop`, with both endpoints included.

## Parameters

`start` and `stop` are finite Lua numbers. `steps` defaults to `100` and must be a non-negative integer: zero returns an empty tensor and one returns `start`. `options` accepts `dtype` (floating, default `float32`), `device`, and boolean `requires_grad`; it may be passed as the third argument when `steps` is omitted.

## Returns

A contiguous tensor with gradient tracking when requested. The constructor is eager.

`sm.geomspace(start, stop, steps, options)` creates a geometric progression with
endpoints matching `start` and `stop`. Both endpoints must be nonzero finite
numbers with the same sign. `steps` defaults to `100`; zero returns an empty
tensor and one returns `start`. `options` accepts floating `dtype`, `device`,
boolean `requires_grad`, and boolean `endpoint` (default `true`; false excludes
`stop` from the sequence denominator). It supports negative endpoints with
matching sign and returns a contiguous tensor/leaf as requested.
