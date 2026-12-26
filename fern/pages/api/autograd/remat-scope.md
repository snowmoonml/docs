---
title: "sm.remat_scope"
---

```lua
sm.remat_scope(options, fn, ...)
```

Sets a scoped policy for built-in activation recomputation.

## Parameters

`options` is a mode string or a table with `mode`, optional `min_bytes` (default `1048576`), and optional `report`. Modes are `off`, `gelu`, and `auto`.

## Returns

The callback's values. The previous policy is restored afterward. A report table counts selected `gelu` or `layer_norm` regions. Inside `sm.vmap`, scoped callbacks run per example through the eager fallback.
