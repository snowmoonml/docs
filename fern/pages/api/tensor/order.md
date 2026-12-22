---
title: "sm.sort, sm.argsort, and sm.topk"
---

```lua
sm.sort(input, axis, options)
Tensor:sort(axis, options)
sm.argsort(input, axis, options)
Tensor:argsort(axis, options)
sm.topk(input, k, axis, options)
Tensor:topk(k, axis, options)
```

## Parameters

`input` is a tensor of rank at least one on CPU or CUDA. `axis` is one-based and defaults to the last axis. `k` is an integer between zero and the axis length, inclusive. You can pass the options table directly in place of an omitted axis.

| Option | Behavior |
| --- | --- |
| `dtype` | Index dtype. Defaults to `"int64"` and accepts `"int32"` when the selected axis fits. |
| `descending` | `sort` and `argsort` default to `false`. Set `true` for descending values. |
| `largest` | `topk` defaults to `true` and returns largest values first. Set `false` for smallest first. |

## Returns

`sort` and `topk` return the values and then their one-based indices. `argsort` returns only the indices. `topk` replaces the selected axis length with `k`. Values retain the input dtype. Equal values keep their original order. NaNs come last in either direction. Gradients for returned floating-point values are routed to the selected input positions.

```lua
local sm = require("snowmoon")
local values, indices = sm.topk(sm.tensor({ 3, 5, 5, 2 }), 2)
print(values:get(1), tonumber(indices:get(1)), tonumber(indices:get(2)))
```

```text
5	2	3
```
