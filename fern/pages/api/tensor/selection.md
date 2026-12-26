---
title: "Minimum, index selection, and cumulative sum"
---

```lua
sm.min(input, axes, keepdim)
sm.amin(input, axes, keepdim)
Tensor:min(axes, keepdim)
sm.argmin(input, axis, keepdim, dtype)
Tensor:argmin(axis, keepdim, dtype)
sm.cumsum(input, axis, dtype)
Tensor:cumsum(axis, dtype)
sm.nonzero(input, options)
Tensor:nonzero(options)
sm.argwhere(input, options)
Tensor:argwhere(options)
sm.isin(elements, test_elements, options)
Tensor:isin(test_elements, options)
```

| Operation | Parameters and result |
| --- | --- |
| `min` | Returns minimum values in the input dtype. Omit `axes` for a full reduction or give a one-based axis or a list of distinct axes. `keepdim = true` keeps reduced axes at size one. Floating-point gradients split evenly across tied minima. |
| `argmin` | Returns the first minimum's one-based index along one axis. Omit the axis to use the logical row-major order of the whole tensor. The first NaN wins. Indices default to `int64`, with `int32` available explicitly. |
| `cumsum` | Returns inclusive running sums in the input shape. Vectors default to axis 1. For higher rank, supply an axis. `int32` input defaults to `int64` output. Other input dtypes are preserved by default. |
| `nonzero` | Returns one row of one-based `int64` coordinates per nonzero input, in logical row-major order. Pass `{ capacity = n }` to return an `{n, rank}` coordinate tensor and a scalar count of all matches, even if more than `n` match. Excess matches are truncated and unused rows are zero-filled. The fixed-capacity form supports JIT. |

```lua
local sm = require("snowmoon")
local ids = sm.indices({3, 1, 2})
print(ids:argmin():get(), ids:cumsum():get(3))
```

```text
2LL	6LL
```


`sm.isin` returns a boolean tensor of the same shape as `elements`, indicating
whether each element equals any flattened element of `test_elements`. Optional
`options.invert` (boolean, default `false`) negates the result; optional
`options.assume_unique` (boolean) is accepted as a caller assertion without
changing results. Empty `test_elements` returns all false (all true when
`invert` is true).
