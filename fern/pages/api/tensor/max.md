---
title: "sm.max"
---

```lua
sm.max(input, axis, keepdim)
sm.amax(input, axis, keepdim)
sm.aminmax(input, axis, keepdim)
Tensor:aminmax(axis, keepdim)
Tensor:max(axis, keepdim)
```

Reduces an axis or the entire input to maximum values.

## Parameters

FP32 is supported on all devices with `max`. CPU and CUDA also accept FP64,
BF16, INT32, and INT64. `axis` and `keepdim` follow [sm.sum](/api/tensor/sum).

## Returns

A tensor on the input device in the input dtype. For differentiable inputs,
ties divide the upstream gradient equally among the maxima in each group.

Use [argmax](/api/tensor/argmax) to get the position of the first maximum.

## Errors

Raises if the reduction has no elements.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({3, 1, 3}, nil, {requires_grad = true})
x:max():backward()
print(("%g %g %g"):format(x.grad:get(1), x.grad:get(2), x.grad:get(3)))
```

```text
0.5 0 0.5
```


`aminmax` returns `(min_value, max_value)` reductions for the same axes.
