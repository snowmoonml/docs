---
title: "sm.scatter_add"
---

```lua
sm.scatter_add(input, axis, indices, source)
Tensor:scatter_add(axis, indices, source)
```

Copies the input and adds each source value to its indexed destination.

## Parameters

Uses the shape, index, and device rules of [scatter](/api/tensor/scatter). Input and source use matching FP32 or BF16 storage.

## Returns

A tensor with the shape and dtype of `input`. Repeated destinations sum. BF16 inputs accumulate in FP32 before conversion back to BF16.

## Notes

CUDA can use atomic additions. Their floating-point accumulation order can vary.

## Example

Two updates target the first element. `scatter` raises an error for duplicate destinations. `scatter_add` sums both contributions into a new tensor.

```lua
local sm = require("snowmoon")
local input = sm.zeros({2})
local positions = sm.indices({1, 1})
local updates = sm.tensor({3, 4})
local replaced = pcall(function() return input:scatter(1, positions, updates) end)
assert(not replaced)
print(table.concat(input:scatter_add(1, positions, updates):to_table(), ","))
```

```text
7,0
```
