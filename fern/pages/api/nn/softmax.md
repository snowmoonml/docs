---
title: "sm.nn.softmax"
---

```lua
sm.nn.softmax(input, axis)
```

Normalizes exponential values along an axis.

## Parameters

`axis` is 1-based and defaults to the last axis for a non-scalar tensor.

## Returns

A Tensor with the input shape.

Use [log_softmax](/api/nn/log-softmax) to compute log probabilities directly.

## Errors

Raises if the reduction axis is empty.
