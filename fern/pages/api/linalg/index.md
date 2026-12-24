---
title: "Linear algebra and einsum"
---

```lua
sm.einsum(equation, ...)
sm.linalg.eye(rows, columns, options)
sm.linalg.trace(input)
sm.linalg.diag(input, offset)
sm.linalg.outer(left, right)
sm.linalg.dot(left, right)
sm.linalg.cholesky(input)
sm.linalg.eigh(input, options)
sm.linalg.svd(input, options)
sm.linalg.qr(input, options)
sm.linalg.solve(matrix, right_hand_side)
sm.linalg.inv(matrix)
sm.linalg.det(matrix)
```

All operations accept `float32` and `float64` tensors on CPU or CUDA (where
the underlying tensor primitives are available). Tensor arguments in a call
must share a device and dtype unless the operation explicitly supports mixed
inputs.

## Einstein summation

`sm.einsum` evaluates named-index tensor contractions. Labels are letters,
repeated labels inside one operand extract a diagonal, and `...` represents
zero or more broadcast batch dimensions. With `->` the right side chooses and
orders output labels; without `->`, output labels are the labels appearing
exactly once across all operands, sorted alphabetically, preceded by the
ellipsis batch dimensions when present.

```lua
local a = sm.randn({ 2, 3, 4 }, sm.random.generator(1))
local b = sm.randn({ 2, 4, 5 }, sm.random.generator(2))
local c = sm.einsum("bij,bjk->bik", a, b) -- batched matrix product

local m = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local diag = sm.einsum("ii->i", sm.tensor({1, 2, 3, 4}, {2, 2}))
local trace = sm.einsum("ii->", sm.tensor({1, 2, 3, 4}, {2, 2}))
local row_sums = sm.einsum("ij->i", m)
```

Multiple operands, explicit contractions, ellipsis broadcasting, repeated
subscripts, scalar operands, and implicit output ordering follow NumPy/PyTorch
einsum conventions. Floating `float32` and `float64` tensors are supported.
Outputs preserve the input dtype and device; the graph supports reverse-mode
autograd and `sm.jit` replay. Invalid subscripts, duplicate output labels,
mismatched repeated dimensions, unknown output labels, and incompatible
dimensions raise errors.

## Products and diagonals

- `sm.linalg.eye(rows, columns, options)` creates an identity matrix. The
  two-argument form `eye(size, options)` creates a square identity. `options`
  accepts `dtype` (`"float32"` or `"float64"`, default `"float32"`) and
  `device`. Matrix construction requires eager execution.
- `sm.linalg.trace(input)` sums the trailing matrix diagonal. It accepts a
  matrix `{n, n}` or a batched tensor `{..., n, n}`, returning a scalar or
  `{...}`; it supports autograd and JIT.
- `sm.linalg.diag(input, offset)` mirrors `torch.diag`. A 1D vector embeds
  itself as a 2D matrix (eager-only construction, differentiable); a 2D tensor
  extracts a diagonal or offset diagonal (`offset` defaults to `0`, positive is
  above the main diagonal, negative is below), handling rectangular matrices
  and empty diagonals. Extraction supports autograd and JIT.
- `sm.linalg.outer(left, right)` forms the 1D outer product `{n, m}`.
- `sm.linalg.dot(left, right)` returns the 1D dot product scalar.

`outer` and `dot` require 1D tensors of matching device and dtype and support
autograd and JIT.

## Factorizations and solves

`sm.linalg.cholesky(input)` returns the lower-triangular factor `L` with
`L * L^T = input` for a symmetric positive-definite matrix. It supports leading
batch dimensions (`{..., n, n}`), autograd, and JIT replay. It reads the lower
triangle and leaves upper-triangle gradients zero. Eager calls validate that
each pivot stays positive and raise `linalg.cholesky requires a positive-definite
matrix`; under JIT the caller must supply a positive-definite input, otherwise
non-finite values propagate.

`sm.linalg.eigh(input, options)` computes the eigendecomposition of a
symmetric matrix `{n, n}` or batched `{..., n, n}` using cyclic Jacobi
rotations. It returns eigenvalues in ascending order with shape `{..., n}` and
orthonormal eigenvectors as columns with shape `{..., n, n}`; for a 2D input
these are `{n}` and `{n, n}`. The optional `options.sweeps` is a positive
integer controlling Jacobi sweeps (default `min(12, max(4, n))`). The optional
eager-only `options.tol` is a positive finite convergence threshold; sweeps stop
early when the maximum off-diagonal absolute value is at most
`tol * max(1, max diagonal absolute value)`. Supplying `tol` during JIT capture
or replay raises explicitly. It supports autograd and JIT replay. Eigenvector
signs are arbitrary and repeated
eigenvalues do not have a unique basis. Rotations replace only the affected
columns/rows through slice+concat updates with precomputed index vectors,
avoiding repeated index construction inside the Jacobi loop; rank-4 and higher
leading batch dimensions are covered by NumPy-reference fixtures.

`sm.linalg.svd(input, options)` computes the reduced (economy) singular value
decomposition of `{..., m, n}` into `U` (`{..., m, k}`), singular values `S`
descending (`{..., k}`), and `Vh` (`{..., k, n}`), where `k = min(m, n)`. It
uses one-sided Jacobi rotations with the same precomputed-index slice+concat
update path; optional `options.sweeps` controls sweeps (default
`min(12, max(4, k))`). The optional eager-only positive `options.tol` stops
sweeps once the Gram matrix off-diagonal maximum is at most
`tol * max(1, max diagonal absolute value)`; it is rejected during JIT capture
or replay. Rank-deficient and zero matrices receive an orthonormal
completion for zero singular columns so `U * diag(S) * Vh` reconstructs the
input. It supports autograd and JIT replay; singular vector signs are arbitrary.

`sm.linalg.qr(input, options)` computes a Householder QR decomposition of
`{..., m, n}`. The default `mode = "reduced"` returns `Q` (`{..., m, k}`) and
upper-triangular `R` (`{..., k, n}`); `mode = "complete"` returns `Q`
(`{..., m, m}`) and `R` (`{..., m, n}`). R entries below the diagonal are
exactly zero. It supports autograd and JIT replay; sign conventions follow
Householder factorization rather than matching another library bit-for-bit.

`sm.linalg.solve(matrix, right_hand_side)` solves `matrix * x = right_hand_side`
using Gaussian elimination with partial pivoting. The matrix has shape
`{n, n}` or batched shape `{..., n, n}`. The right-hand side is a vector
`{..., n}` or matrix `{..., n, k}` with matching batch dimensions, so batched
solves produce `{..., n}` or `{..., n, k}`. Matrix and right-hand side must
share device and dtype. A singular matrix raises an error.
`sm.linalg.inv(matrix)` solves against an identity matrix with the same
leading batch shape and returns `{..., n, n}`. `sm.linalg.det(matrix)` returns
a scalar for a 2D matrix or `{...}` for batched matrices; a singular
determinant is zero. All three support batched leading dimensions,
reverse-mode autograd, CPU/CUDA execution, and `sm.jit` replay. Eager calls
raise on singular `solve`/`inv` matrices; under JIT replay pivoting does not
read values, so callers must supply nonsingular matrices (singular inputs
produce non-finite values). The decompositions `eigh`, `svd`, and `qr` also
support batched leading dimensions (including multiple batch axes tested at
rank 4), autograd, and JIT replay. Rank-4 NumPy 2.5.4 reference values live in
`tests/fixtures/linalg_higher_rank.lua`.

```lua
local sm = require("snowmoon")
local linalg = sm.linalg
local a = sm.tensor({4, 0, 0, 9}, {2, 2})
local b = sm.tensor({4, 9})
local x = linalg.solve(a, b)
local l = linalg.cholesky(a)
local reconstructed = sm.einsum("ij,jk->ik", l, l:transpose(1, 2))
print(x:get(1), x:get(2), l:get(1, 1), l:get(2, 2), reconstructed:get(2, 2))
```

```text
1 1 2 3 9
```

See [Tensor creation and methods](/api/tensor) and [Autograd](/api/autograd)
for the underlying operations.
