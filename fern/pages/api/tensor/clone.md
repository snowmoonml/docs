---
title: "sm.clone"
---

```lua
sm.clone(input, options)
Tensor:clone(options)
```

Copies a tensor into independent storage on the same device. The result preserves the shape, dtype, and values. During autograd, gradients pass from the copy back to the input.

## Parameters

- `input` is a tensor.
- `options.memory_format` defaults to `"preserve"`. A dense, non-overlapping view, such as a transpose, keeps its strides. Views with gaps or repeated elements are packed into contiguous storage.
- Use `options.memory_format = "contiguous"` to always store the result in contiguous row-major order.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local t = x:transpose(1, 2)
local preserved = t:clone()
local packed = t:clone({ memory_format = "contiguous" })
print(table.concat(preserved:strides(), ", ")) -- 1, 3
print(table.concat(packed:strides(), ", ")) -- 2, 1
```

Combine [`detach`](/api/tensor/detach) and `clone` to make an independent snapshot without a gradient connection.
