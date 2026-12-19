---
title: "sm.detach"
---

```lua
sm.detach(input)
Tensor:detach()
```

Returns a new tensor with gradient tracking disabled. It retains the input's device, dtype, shape, strides, storage, and version counter.

## Storage and gradients

Writes through either tensor are visible through the other. A write changes the shared version and can cause backward to reject a saved value. The original tensor keeps its autograd history. Calling `:requires_grad_()` on the detached floating-point tensor starts a new leaf.

To take a snapshot with independent storage, use `x:detach():clone()`.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({ 2, 3 }, nil, { requires_grad = true })
local target = x:detach()
local loss = (x * target):sum()
loss:backward()
print(x.grad:get(1), x.grad:get(2)) -- 2  3
```
