---
title: "sm.to_table"
---

```lua
sm.to_table(input, options)
Tensor:to_table(options)
```

Reads a tensor into Lua values in logical index order. A vector gives a flat table, a matrix gives a table of rows, and a scalar gives one value. The optional `{ flat = true }` always returns one row-major table.

## Values and shapes

The result is independent of the tensor's storage. Transposes, slices, and expanded views use their logical values. Zero-length dimensions produce empty tables at the corresponding nesting level.

Floats and `int32` become Lua numbers. `int64` values remain exact signed LuaJIT `int64_t` values. For a round trip that preserves shape and dtype, pass `tensor:shape()` and `tensor:dtype()` separately.

## Execution

This is an eager read and does not record a gradient. A nonempty CUDA tensor uses one synchronous device-to-host transfer, after packing a strided view if needed.

## Example

```lua
local sm = require("snowmoon")
local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2)
local rows = x:to_table()
print(rows[2][1], rows[2][2]) -- 2  5

local flat = x:to_table({ flat = true })
print(table.concat(flat, ", ")) -- 1, 4, 2, 5, 3, 6
local restored = sm.tensor(flat, x:shape(), { dtype = x:dtype() })
print(restored:get(3, 2)) -- 6
```
