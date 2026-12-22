---
title: "sm.reshape"
---

```lua
sm.reshape(input, shape)
Tensor:reshape(shape)
sm.flatten(input, start_axis, end_axis)
Tensor:flatten(start_axis, end_axis)
sm.squeeze(input, axis)
Tensor:squeeze(axis)
sm.unsqueeze(input, axis)
Tensor:unsqueeze(axis)
Tensor:contiguous()
```

Changes the tensor shape with the same logical element order.

## Parameters

`input` must be contiguous. `shape` is a dense table of explicit nonnegative extents with the same element count.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input.

## Errors

Raises for noncontiguous input, an invalid extent, or a changed element count. Use `Tensor:contiguous()` or `clone({memory_format = "contiguous"})` to pack a strided view before reshaping. This copies in the view's logical order.

`flatten` combines a one-based axis range into one extent. The default range is
the whole tensor; negative axes count from the right. `flatten` returns the
input unchanged when the range is already one axis and packs non-contiguous
inputs before reshaping. `squeeze` removes one or all extent-one axes, and
`unsqueeze` inserts an extent-one axis at a one-based position. Both are views
when used through the registry operator and support autograd and JIT.
`Tensor:contiguous()` returns the tensor itself when it is already contiguous
and otherwise returns a contiguous copy.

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
