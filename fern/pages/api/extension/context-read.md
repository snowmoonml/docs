---
title: "OperatorContext:read"
---

```lua
OperatorContext:read(tensor)
```

Borrows a read-only native pointer to a tensor's first logical element.

## Parameters

The tensor must be an operator input or context allocation. Apply its strides in native code. Keep the pointer within the callback.

## Returns

A typed const FFI pointer. Empty tensors return a null pointer.
