---
title: "Finite values and truth reductions"
---

```lua
sm.isfinite(input)
Tensor:isfinite()
sm.isinf(input)
Tensor:isinf()
sm.isnan(input)
sm.isposinf(input)
Tensor:isposinf()
Tensor:isneginf()
sm.isneginf(input)
Tensor:isnan()
sm.all(input, axes, keepdim)
Tensor:all(axes, keepdim)
sm.any(input, axes, keepdim)
sm.count_nonzero(input, options)
Tensor:count_nonzero(options)
Tensor:any(axes, keepdim)
```

`isfinite`, `isinf`, and `isnan` return boolean tensors with the input
shape. `all` and `any` reduce a boolean or numeric tensor, treating nonzero
numbers as true. Use one-based axes, omit them to reduce all dimensions,
or give an empty list to preserve the shape. `keepdim` retains the reduced
axes at size one. An empty group returns true for `all` and false for `any`.
Read an individual boolean with `get`.



`sm.count_nonzero(input, options)` counts nonzero elements and returns an
int64 tensor. Options accept `axis` (one-based or negative) and boolean
`keepdim`.


`isposinf` returns a boolean tensor true only at positive infinity values.


`isneginf` returns a boolean tensor true only at negative infinity values.
