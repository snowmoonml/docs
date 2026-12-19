---
title: "sm.permute"
---

```lua
sm.permute(input, axes)
Tensor:permute(axes)
```

Reorders axes. Output axis `i` takes the size and stride of input axis `axes[i]`.

## Parameters

`axes` must contain every 1-based input axis exactly once.

## Returns

Returns a view with the input dtype and device. Storage and the version counter are shared with the input.

## Errors

Raises for a missing, repeated, or out-of-range axis.
