---
title: "sm.grad"
---

```lua
sm.grad(fn)
```

Builds a callable for first-order gradients.

## Parameters

`fn` receives one or more floating-point tensors and returns one tensor with exactly one element. Every argument is differentiated.

## Returns

A function returning one FP32 tensor per argument, with the input shape and device. Unused inputs receive zeros. The call leaves the input `.grad` fields unchanged.

## Errors

Nested `sm.grad` requires higher-order differentiation. Read more in [autograd notes](/autograd-notes).

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({3}, {})
local gradient = sm.grad(function(value) return value * value end)
print(gradient(x):get()) -- 6
```
