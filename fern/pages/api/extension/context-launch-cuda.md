---
title: "OperatorContext:launch_cuda"
---

```lua
OperatorContext:launch_cuda(name, count, arguments)
```

Enqueues a declared CUDA kernel on Snowmoon's stream.

## Parameters

`name` is a registered CUDA kernel. `count` is a nonnegative work-item count. `arguments` is a one-element FFI struct array matching the by-value kernel parameter.

## Returns

No values. Zero work submits no kernel.

## Errors

Raises outside an active CUDA operator callback or for an invalid kernel name or argument.
