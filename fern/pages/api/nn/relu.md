---
title: "sm.nn.ReLU"
---

```lua
sm.nn.ReLU()
sm.nn.relu(input)
Tensor:relu()
sm.relu_(destination)
Tensor:relu_()
```

Constructs a rectified linear unit and its functional and Tensor-method forms.

## Returns

A parameter-free Module whose output has the same shape as its input. The functional and method forms map negative inputs to zero and return a tensor with the same shape, dtype, and device. The backward derivative at zero is zero. Composed from `where` and `lt`, so it supports autograd and JIT tracing.
