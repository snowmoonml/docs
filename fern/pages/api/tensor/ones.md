---
title: "sm.ones"
---

```lua
sm.ones(shape, options)
```

Creates a contiguous tensor filled with ones. Equivalent to [`sm.full(shape, 1, options)`](/api/tensor/full), with the same shape rules and options.

```lua
local sm = require("snowmoon")
local gain = sm.ones({8}, { requires_grad = true })
print(gain:get(1), gain:dtype()) -- 1, float32
```
