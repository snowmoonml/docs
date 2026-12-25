---
title: "sm.reshape"
---

```lua
sm.reshape(input, shape)
sm.view(input, shape)
Tensor:reshape(shape)
Tensor:view(shape)
```

Changes the tensor shape with the same logical element order.

## Parameters

`input` must be contiguous. `shape` is a dense table of explicit nonnegative extents with the same element count.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input.

## Errors

Raises for noncontiguous input, an invalid extent, or a changed element count. Use `clone({memory_format = "contiguous"})` to pack a strided view before reshaping. This copies in the view's logical order.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({10, 20, 30, 40, 50, 60}, {2, 3})
local transposed = x:transpose(1, 2)
local ok = pcall(function() return transposed:reshape({6}) end)
assert(not ok)
local packed = transposed:clone({memory_format = "contiguous"})
print(table.concat(packed:reshape({6}):to_table(), ","))
```

```text
10,40,20,50,30,60
```


`sm.view` is an alias for `sm.reshape`.
