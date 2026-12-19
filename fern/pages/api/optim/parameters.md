---
title: "Optimizer:parameters"
---

```lua
Optimizer:parameters()
```

Reads the optimizer's parameter order.

## Returns

A shallow copy of the parameter list. Each entry refers to the original tensor. For a grouped optimizer, parameters appear in group order, then in the order supplied within each group.
