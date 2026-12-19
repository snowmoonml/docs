---
title: "sm.select"
---

```lua
sm.select(input, axis, index)
Tensor:select(axis, index)
```

Takes one position along an axis and removes that axis.

## Parameters

`axis` and `index` are 1-based. `index` must be within the extent of `axis`.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input. A one-dimensional input produces a scalar view.
