---
title: "sm.reshape"
---

```lua
sm.reshape(input, shape)
Tensor:reshape(shape)
```

Changes the tensor shape with the same logical element order.

## Parameters

`input` must be contiguous. `shape` is a dense table of explicit nonnegative extents with the same element count.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input.

## Errors

Raises for noncontiguous input, an invalid extent, or a changed element count.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4}):reshape({2, 2})
print(x:get(2, 2)) -- 4
```
