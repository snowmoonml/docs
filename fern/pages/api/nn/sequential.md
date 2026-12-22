---
title: "sm.nn.Sequential"
---

```lua
sm.nn.Sequential(...)
```

Composes modules in order. Accepts module arguments positionally or one dense table of modules. Each layer receives the previous output.

## Returns

A callable Module whose children are registered as `"1"`, `"2"`, and so on. Parameters appear in `named_parameters()` and `state_dict()` in child order. `train()` and `eval()` propagate to all children, and `sm.jit` can compile the container for inference. An empty sequence returns its input unchanged.
