---
title: "Tensor:requires_grad"
---

```lua
Tensor:requires_grad()
sm.requires_grad(input)
sm.requires_grad_(input, flag)
```

Returns whether the tensor participates in the current autograd graph.

## Returns

A boolean. This is an eager query.



`sm.requires_grad_(input, flag)` is the functional setter form: `flag` defaults
to true when omitted and must be a boolean otherwise; returns the tensor.
