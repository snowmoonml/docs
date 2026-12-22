---
title: "sm.nn.softmax"
---

```lua
sm.nn.softmax(input, axis)
sm.nn.Softmax(axis)
sm.nn.LogSoftmax(axis)
```

Normalizes exponential values along an axis.

## Parameters

`axis` is 1-based and defaults to the last axis for a non-scalar tensor.

## Returns

A Tensor with the input shape.

Use [log_softmax](/api/nn/log-softmax) to compute log probabilities directly.
`sm.nn.Softmax(axis)` and `sm.nn.LogSoftmax(axis)` are parameter-free module
wrappers; omit `axis` to use the last dimension.

## Errors

Raises if the reduction axis is empty.
