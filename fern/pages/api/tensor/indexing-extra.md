---
title: "Index add, index copy, and index fill"
---

```lua
sm.index_add(input, axis, indices, source, options)
Tensor:index_add(axis, indices, source, options)
sm.index_add_(input, axis, indices, source, options)
Tensor:index_add_(axis, indices, source, options)
sm.index_copy(input, axis, indices, source)
Tensor:index_copy(axis, indices, source)
sm.index_copy_(input, axis, indices, source)
Tensor:index_copy_(axis, indices, source)
sm.index_fill(input, axis, indices, value)
Tensor:index_fill(axis, indices, value)
sm.index_fill_(input, axis, indices, value)
Tensor:index_fill_(axis, indices, value)
```

`index_add` accumulates `alpha * source` (default `alpha = 1`) into the input
along `axis` at one-based indices, returning a new tensor; duplicate indices
accumulate. `index_copy` overwrites the selected positions instead, and
`index_fill` writes a scalar number/boolean into them. `indices` must be a 1D
int32/int64 tensor on the input device and `source` must match the input rank
and non-indexed dimensions. The trailing-underscore forms write back into the
receiver eagerly and return it.
