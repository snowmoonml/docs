---
title: "Tensor:get"
---

```lua
Tensor:get(...)
Tensor:item()
```

Reads the value at one logical position. `Tensor:item()` is a convenience for
a tensor with exactly one element in any shape, including a scalar shape `{}`.

## Parameters

Pass exactly one 1-based index per axis. A scalar takes zero indices.

## Returns

A Lua number, or an exact LuaJIT `int64_t` for `int64` storage. Reading a CUDA tensor makes a synchronous device-to-host copy for each call. Use [`to_table()`](/api/tensor/to-table) to read all values with one bulk transfer.

## Errors

Raises on invalid indices or while reading a symbolic tensor inside capture.
