---
title: "OperatorContext:empty"
---

```lua
OperatorContext:empty(shape, dtype)
```

Allocates an uninitialized tensor on the device selected for the registered operator.

## Parameters

`shape` is a dense shape table. `dtype` defaults to the first tensor input's dtype.

## Returns

A Tensor that can be read and written through the active context.
