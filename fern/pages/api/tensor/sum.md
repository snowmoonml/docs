---
title: "sm.sum"
---

```lua
sm.sum(input, axis, keepdim)
Tensor:sum(axis, keepdim)
sm.prod(input, axis, keepdim)
Tensor:prod(axis, keepdim)
```

Sums the input values.

## Parameters

Use FP32 input on supported devices or FP64 on CPU and CUDA. `axis` is a
one-based dimension or a list of distinct dimensions. If omitted, reduce
all dimensions. `keepdim` defaults to `false`.

## Returns

A tensor on the input device, with FP64 preserved. A reduced axis disappears
unless `keepdim` is true, in which case it has extent `1`. Reducing all axes
without `keepdim` produces a scalar. An empty reduction returns zero. Backward
broadcasts the upstream gradient over the original axes.

Use [mean](/api/tensor/mean) to average the values. See [numerical behavior](/numerics) for integer and BF16 inputs.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local rows = x:sum(2, true)
print(("%g %g"):format(rows:get(1, 1), rows:get(2, 1)))
```

```text
6 15
```


`sm.prod` multiplies values along an axis or across all dimensions. It
supports BF16 fallback, empty products equal to one, autograd, and `keepdim`.
