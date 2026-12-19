---
title: "Module:parameters"
---

```lua
Module:parameters()
```

Visits registered parameters and child modules.

## Returns

A new dense array of Tensor objects. Shared parameter objects are returned only once.

Parameters appear in registration order. Each module's own parameters come before its child modules. Use [`named_parameters()`](/api/nn/module-named-parameters) for the same traversal with names.
