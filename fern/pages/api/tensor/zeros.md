---
title: "sm.zeros"
---

```lua
sm.zeros(shape, options)
```

Creates a contiguous tensor filled with zeros. Equivalent to [`sm.full(shape, 0, options)`](/api/tensor/full), with the same shape rules and options.

```lua
local sm = require("snowmoon")
local bias = sm.zeros({8}, { requires_grad = true })
print(bias:get(1), bias:dtype()) -- 0, float32
```
