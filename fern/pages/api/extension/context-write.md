---
title: "OperatorContext:write"
---

```lua
OperatorContext:write(tensor)
```

Borrows a writable native pointer during the callback.

## Parameters

The tensor must be a context allocation or a declared mutable input with writable, nonoverlapping layout.

## Returns

A typed FFI pointer. The storage version is bumped on first write access for each nonempty buffer.

## Errors

Raises for a closed context or undeclared mutation.
