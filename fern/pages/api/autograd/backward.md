---
title: "Tensor:backward"
---

```lua
Tensor:backward(gradient, options)
```

Accumulates gradients into participating leaves.

## Parameters

`gradient` is optional for a one-element result and defaults to a seed of one.
Other result sizes require an explicit seed with the same shape and device.
Use FP64 for FP64 results and FP32 for other floating results.
`options.retain_graph` defaults to `false`.

## Returns

No values. Leaf `.grad` fields receive the summed contributions.

## Errors

Raises for a consumed graph, an untracked result, a mismatched seed, or a saved value modified before backward.
