---
title: "sm.grad"
---

```lua
sm.grad(fn, options)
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


`sm.grad(fn, options)` accepts an optional options table with `argnums` (one
one-based position or a nonempty dense list of distinct positions) selecting
which arguments to differentiate. Calls return gradients for the selected
positions in order; with one selected position the gradient tensor is returned
directly. `has_aux = true` (boolean) expects `fn` to return the scalar loss and
one auxiliary Lua value; calls append that unchanged auxiliary value after the
gradient(s), so a single differentiated position returns `gradient, aux` and
multiple positions return `gradient1, ..., aux`. Other options are rejected.
