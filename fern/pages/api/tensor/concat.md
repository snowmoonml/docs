---
title: "sm.concat"
---

```lua
sm.concat(tensors, axis, options)
sm.cat(tensors, axis, options)
sm.concatenate(tensors, axis, options)
sm.vstack(tensors, options)
sm.hstack(tensors, options)
sm.row_stack(tensors, options)
sm.column_stack(tensors, options)
```

Joins a nonempty list of tensors along an existing 1-based axis.

## Parameters

All inputs must share a rank and device, with equal extents outside `axis`. Both `options.dtype` and `options.casting` are optional.

- With neither option, Snowmoon promotes to a common dtype. Matching dtypes are preserved. Mixed floats use `float32`. Mixed integers use `int64`. In a mix of integers and floats, the floats determine the dtype.
- `casting = "safe"` requires that every source dtype fit in the output dtype without precision loss. It allows equal dtypes, `bfloat16` to `float32`, and `int32` to `int64`.
- `dtype` sets the output type and uses safe casting by default. To request a conversion that can lose precision, pass both `dtype` and `casting = "unsafe"`.

## Returns

A contiguous tensor whose selected extent is the sum of the input extents. To add a new axis, use [`sm.stack`](/api/tensor/stack).

## Errors

Raises if the input list is empty or the inputs disagree on rank, device, or an extent outside the selected axis. Unsafe float-to-integer casts truncate toward zero and reject out-of-range values.

## Example

```lua
local sm = require("snowmoon")
local integers = sm.indices({3, 4})
local floats = sm.tensor({1.5, 2.5})
local joined = sm.concat({integers, floats}, 1)
print(joined:get(1), joined:get(4)) -- 3  2.5
```


`sm.cat` is an alias for `sm.concat`.


`sm.vstack` stacks 1D tensors as rows and concatenates higher-rank tensors along
the first axis. `sm.hstack` concatenates 1D tensors along their only axis and
higher-rank tensors along the second axis.


`sm.row_stack` aliases `sm.vstack`. `sm.column_stack` stacks 1D tensors as
columns in a 2D tensor and concatenates higher-rank tensors along the second
axis.
