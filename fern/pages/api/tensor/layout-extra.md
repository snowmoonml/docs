---
title: "Nanargmin, narrow, and shape-matching helpers"
---

```lua
sm.nanargmin(input, axis, keepdim)
Tensor:nanargmin(axis, keepdim)
sm.narrow(input, axis, start, length)
Tensor:narrow(axis, start, length)
sm.view_as(input, other)
Tensor:view_as(other)
sm.reshape_as(input, other)
Tensor:reshape_as(other)
sm.expand_as(input, other)
Tensor:expand_as(other)
sm.atleast_1d(input)
Tensor:atleast_1d()
sm.atleast_2d(input)
Tensor:atleast_2d()
sm.atleast_3d(input)
Tensor:atleast_3d()
sm.unflatten(input, axis, sizes)
Tensor:unflatten(axis, sizes)
```

`nanargmin` ignores NaNs by replacing them with `+inf` before selecting the
first minimum (all-NaN slices select index `1`). `narrow` returns a slice of
`length` elements starting at one-based `start` along `axis`, preserving
gradients and supporting empty lengths. `view_as` and `reshape_as` reshape the
input to another tensor's shape (packing non-contiguous inputs first), while
`expand_as` broadcasts the input to another tensor's shape.


`atleast_1d` promotes a scalar to a one-element vector and leaves higher-rank
inputs unchanged. `atleast_2d` promotes scalars to `{1, 1}` and vectors to
`{1, n}` while leaving rank-2+ inputs unchanged.


`unflatten` replaces one axis with a dense array of positive sizes whose product
equals that axis extent, returning a contiguous reshape.


`atleast_3d` promotes scalars to `{1, 1, 1}`, vectors to `{1, n, 1}`, and
matrices to `{m, n, 1}`, leaving rank-3+ tensors unchanged.
