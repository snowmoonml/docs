---
title: "sm.transpose"
---

```lua
sm.transpose(input, first, second)
Tensor:transpose(first, second)
```

Swaps two axes by swapping their sizes and strides.

## Parameters

`first` and `second` are required 1-based axes in the input rank.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input.
