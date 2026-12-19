---
title: "sm.argmax"
---

```lua
sm.argmax(input, axis, keepdim, dtype)
Tensor:argmax(axis, keepdim, dtype)
```

Returns the position of the first maximum in each reduction slice.

## Parameters

- `input` is a tensor of dtype `float32`, `bfloat16`, `int32`, or `int64`. Views are supported.
- `axis` is a 1-based dimension. Omit it to search the entire tensor in logical row-major order.
- `keepdim` defaults to `false` and removes the reduced axis. With `true`, each reduced axis has extent 1.
- `dtype` defaults to `"int64"`. Pass `"int32"` when the reduction length is at most `2^31 - 1`.

## Returns

A new integer tensor on the input device. Indices are 1-based. When no axis is supplied and `keepdim` is false, the result is a scalar containing the flat index. If a slice contains NaNs, its result is the index of the first NaN.

## Errors

Raises for an invalid axis, an empty reduction dimension, an unsupported output dtype, or a reduction length that exceeds the requested index type.

## Example

```lua
local sm = require("snowmoon")
local logits = sm.tensor({2, 7, 7, 9, 3, 1}, {2, 3})
local ids = logits:argmax(2, true, "int32")
print(ids:get(1, 1), ids:get(2, 1)) -- 2  1
print(logits:gather(2, ids):get(1, 1)) -- 7
```
