---
title: How autograd handles gradients
description: Understand accumulated gradients, graph reuse, and writes through views.
---

## Where gradients go

`loss:backward()` adds gradients to participating leaf tensors. A parameter
used twice in one forward receives both contributions. Separate forward and
backward passes also accumulate into the same parameter until you clear it.

```lua
local sm = require("snowmoon")
local x = sm.tensor({2}, {}, { requires_grad = true })
local loss = x * x + x
loss:backward()
print(x.grad:get()) -- 5
```

Use `optimizer:zero_grad()` before a normal update. For microbatch
accumulation, scale each microbatch's loss by its share of the effective
batch, clear gradients once before the first backward, and step after the
last. Use [`sm.grad`](/tensors#differentiate-a-function) to return gradients
as values.

## Reuse a forward pass

By default, backward releases the records it uses. If an error says the
graph was already consumed, rerun the forward. To run backward twice through
the same forward, retain its records on the first call. Continue the
previous example with the same `x`.

```lua
x:zero_grad()
local shared = x * x
shared:backward(nil, { retain_graph = true })
shared:backward()
print(x.grad:get()) -- 8
```

For a result with multiple elements, pass an FP32 gradient seed with
matching shape and device as the first argument.

## Keep saved values valid

Views share storage with their base tensors. A write through a view can
invalidate a value saved for backward. Snowmoon tracks a version on the
shared storage and checks it when running the derivative rule.

Apply manual parameter updates under `sm.no_grad` after backward. If a
parameter changes between forward and backward, rerun the forward before
differentiating. See [activation recomputation](/recomputation) for regions
whose saved intermediates take substantial memory.
