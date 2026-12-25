---
title: "sm.nn.softmax"
---

```lua
sm.nn.softmax(input, axis)
sm.nn.Softmax(axis)
sm.nn.LogSoftmax(axis)
sm.nn.Softmax2d()
sm.nn.LogSoftmax2d()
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


## `sm.nn.Softmax2d()` and `sm.nn.LogSoftmax2d()`

Parameter-free spatial normalization modules for channels-last
`{..., height, width, channels}` tensors. They apply softmax or log-softmax along
the final channel axis and require at least three dimensions.
