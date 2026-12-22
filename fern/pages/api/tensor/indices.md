---
title: "sm.indices"
---

```lua
sm.indices(values, shape, options)
```

Creates a contiguous integer tensor for indexing operations.

## Parameters

`values` and `shape` follow [sm.tensor](/api/tensor/tensor). The optional `options` accepts `device` and `dtype`. The dtype defaults to `int64`. Use `{ dtype = "int32" }` for compact indices when all values fit. Reading an `int64` element returns a LuaJIT `int64_t`. Use `tonumber` for Lua table keys or APIs that require a Lua number when the value fits its exact range.

## Returns

An integer Tensor. Bounds are checked by the consuming operation against the indexed axis.

Use these tensors with [gather](/api/tensor/gather), [take_along_axis](/api/tensor/take-along-axis), [scatter](/api/tensor/scatter), [scatter_add](/api/tensor/scatter-add), [Embedding](/api/nn/embedding), and [cross_entropy](/api/nn/cross-entropy). IDs start at 1. Embedding can also reserve ID 0 for padding.

## Errors

A non-integer dtype or an integer value outside the dtype's range raises an error.
