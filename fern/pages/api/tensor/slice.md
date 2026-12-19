---
title: "sm.slice"
---

```lua
sm.slice(input, axis, first, last, step)
Tensor:slice(axis, first, last, step)
```

Takes a strided slice along a single axis using inclusive bounds.

## Parameters

`axis` is 1-based. `first` defaults to `1` and may be at most `extent + 1`. `last` defaults to `extent` and can be zero for an empty slice. `step` defaults to `1` and must be positive.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input. The result is empty along the selected axis if `last < first`.
