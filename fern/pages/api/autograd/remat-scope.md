---
title: "sm.remat_scope"
---

```lua
sm.remat_scope(options, fn, ...)
```

Sets a scoped policy for built-in activation recomputation.

## Parameters

`options` is a mode string or a table with `mode`, optional `min_bytes` (default `1048576`), and optional `report`. Modes are `off`, `auto`, `gelu`, `relu`, `silu`, `batch_norm`, `layer_norm`, `rms_norm`, `group_norm`, `softmax`, and `attention`.

## Returns

The callback's values. The previous policy is restored afterward. A report table counts each selected region by mode name (`gelu`, `relu`, `silu`, `batch_norm`, `layer_norm`, `rms_norm`, `group_norm`, `softmax`, or `attention`). `group_norm` wraps eligible eager tracked CUDA GroupNorm/InstanceNorm calls (including affine weight/bias bytes in the estimate) with transparent fallback gates. `softmax` wraps eligible eager tracked CUDA `sm.nn.softmax`/`sm.nn.log_softmax`/`Tensor:softmax`/`Tensor:log_softmax` calls (including the module and 2D wrappers) using a byte estimate from input storage, with transparent no-grad/higher-order/capture/replay fallbacks. Inside `sm.vmap`, scoped callbacks run per example through the eager fallback.
