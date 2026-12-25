---
title: "sm.expand"
---

```lua
sm.expand(input, shape)
sm.broadcast_to(input, shape)
Tensor:expand(shape)
```

Broadcasts a tensor to the requested shape using zero strides on expanded axes.

## Parameters

`shape` must have at least the input rank. From the trailing side, each original extent must match its target or be `1`.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input.

## Errors

Writing through an expanded view with overlapping elements raises an error. In backward, gradients sum over the expanded axes.


`sm.broadcast_to` is an alias for `sm.expand`.
