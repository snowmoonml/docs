---
title: "Index add, index copy, index fill, and N-dimensional gather/scatter"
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
sm.gather_nd(input, indices)
Tensor:gather_nd(indices)
sm.scatter_nd(input, indices, updates, options)
Tensor:scatter_nd(indices, updates, options)
```

`index_add` accumulates `alpha * source` (default `alpha = 1`) into the input
along `axis` at one-based indices, returning a new tensor; duplicate indices
accumulate. `index_copy` overwrites the selected positions instead, and
`index_fill` writes a scalar number/boolean into them. `indices` must be a 1D
int32/int64 tensor on the input device and `source` must match the input rank
and non-indexed dimensions. `index_add`, `index_copy`, and `index_fill` are
traceable through their scatter primitives (`sm.jit`, `sm.vmap`, autograd where
differentiable, and ONNX export); `index_fill` casts through float64 for
integer/BF16 fills and supports boolean fills, and an empty index list leaves
the input unchanged. The trailing-underscore forms write back into the receiver
eagerly and return it.

`gather_nd` indexes the leading dimensions of `input` with a coordinate tensor
whose last axis has length `k` (one-based coordinates), returning shape
`indices.shape[1..-2]` followed by `input.shape[k+1..]`. `indices` must be an
int32/int64 tensor on the input device with `1 <= k <= input rank`. When
`k = input rank`, the result is a scalar per coordinate prefix; an empty
coordinate prefix returns an empty result with the trailing shape preserved.
`gather_nd` supports eager CPU/CUDA, reverse-mode autograd, `sm.jit`,
`sm.vmap`, and ONNX export.

`scatter_nd` writes `updates` into a copy of `input` at the coordinate prefixes
described by `indices`; `updates` has shape `indices.shape[1..-2]` followed by
`input.shape[k+1..]` and must share dtype/device with `input`. Options are
`reduction = "none"` (default; duplicate destinations are rejected by the
scatter primitive) or `reduction = "add"` (duplicates accumulate; requires a
floating-point input). Both operations validate coordinate bounds eagerly and
reject invalid shapes, dtypes, devices, and unknown options; the scatter
composition is differentiable, JIT/vmap traceable, and ONNX exportable through
the underlying gather/scatter primitives.
