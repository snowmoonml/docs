---
title: "Linear algebra and einsum"
---

```lua
sm.einsum(equation, ...)
sm.eye(rows, columns, options)
sm.diag(input, offset)
sm.trace(input, options)
sm.outer(input, right)
sm.dot(input, right)
sm.cross(input, right, options)
sm.diag_embed(input, options)
sm.qr(input, options)
sm.cholesky(input, options)
sm.vecdot(left, right, options)
sm.matrix_transpose(input)
Tensor:vecdot(right, options)
Tensor:matrix_transpose()
sm.solve(matrix, right_hand_side)
sm.inv(matrix)
sm.det(matrix)
sm.pinv(matrix, options)
sm.svd(input, options)
sm.lu(input)
sm.lu_solve(P, L, U, right_hand_side, options)
sm.eigh(input, options)
sm.lstsq(matrix, right_hand_side, options)
sm.matrix_rank(input, options)
sm.cond(input, options)
sm.svdvals(input, options)
sm.eigvalsh(input, options)
sm.orth(input)
sm.matrix_power(input, exponent)
sm.matrix_exp(input, options)
sm.matrix_norm(input, options)
sm.vector_norm(input, options)
sm.cov(input, options)
sm.corrcoef(input)
sm.cholesky_solve(matrix, right_hand_side, options)
sm.solve_triangular(matrix, right_hand_side, options)
sm.cholesky_inverse(factor, options)
sm.slogdet(input)
sm.vander(input, options)
sm.polar(input)
Tensor:diag(offset)
Tensor:trace(options)
Tensor:outer(other)
Tensor:dot(other)
Tensor:cross(other, options)
Tensor:diag_embed(options)
Tensor:diagonal(options)
Tensor:diagflat(options)
Tensor:matrix_norm(options)
Tensor:vector_norm(options)
Tensor:cov(options)
Tensor:corrcoef()
Tensor:det()
Tensor:inv()
Tensor:solve(right_hand_side)
Tensor:cholesky()
Tensor:qr(options)
Tensor:pinv(options)
Tensor:lstsq(right_hand_side)
Tensor:matrix_rank(options)
Tensor:cond(options)
Tensor:slogdet()
Tensor:tensorinv(options)
Tensor:matrix_power(exponent)
Tensor:matrix_exp(options)
Tensor:polar()
Tensor:vander(options)
Tensor:solve_triangular(right_hand_side, options)
Tensor:cholesky_solve(right_hand_side, options)
Tensor:cholesky_inverse(options)
Tensor:svd(options)
Tensor:lu()
Tensor:eigh(options)
Tensor:svdvals(options)
Tensor:eigvalsh(options)
Tensor:orth()
sm.tensorinv(input, options)
sm.multi_dot(tensors)
sm.diagonal(input, options)
sm.diagflat(input, options)
sm.linalg.eye(rows, columns, options)
sm.linalg.trace(input, options)
sm.linalg.diag(input, offset)
sm.linalg.diag_embed(input, options)
sm.linalg.diagonal(input, options)
sm.linalg.diagflat(input, options)
sm.linalg.outer(left, right)
sm.linalg.dot(left, right)
sm.linalg.cross(left, right, options)
sm.linalg.vector_norm(input, options)
sm.linalg.matrix_norm(input, options)
sm.linalg.cov(input, options)
sm.linalg.corrcoef(input)
sm.linalg.vecdot(left, right, options)
sm.linalg.matrix_transpose(input)
sm.linalg.cholesky_inverse(factor, options)
sm.linalg.polar(input)
sm.linalg.vander(input, options)
sm.linalg.matrix_exp(input, options)
sm.linalg.tensorinv(input, options)
sm.linalg.multi_dot(tensors)
sm.linalg.cholesky(input)
sm.linalg.eigh(input, options)
sm.linalg.svd(input, options)
sm.linalg.lu(input)
sm.linalg.lu_solve(P, L, U, right_hand_side, options)
sm.linalg.svdvals(input, options)
sm.linalg.eigvalsh(input, options)
sm.linalg.orth(input)
sm.linalg.pinv(input, options)
sm.linalg.matrix_power(input, exponent)
sm.linalg.matrix_rank(input, options)
sm.linalg.cond(input, options)
sm.linalg.qr(input, options)
sm.linalg.lstsq(matrix, right_hand_side, options)
sm.linalg.solve(matrix, right_hand_side)
sm.linalg.solve_triangular(matrix, right_hand_side, options)
sm.linalg.cholesky_solve(matrix, right_hand_side, options)
sm.linalg.inv(matrix)
sm.linalg.det(matrix)
sm.linalg.slogdet(matrix)
sm.addmm(input, mat1, mat2, options)
Tensor:addmm(mat1, mat2, options)
sm.addmv(input, mat, vec, options)
Tensor:addmv(mat, vec, options)
sm.addbmm(input, batch1, batch2, options)
Tensor:addbmm(batch1, batch2, options)
sm.cdist(x1, x2, options)
Tensor:cdist(x2, options)
sm.tensordot(a, b, axes)
Tensor:tensordot(b, axes)
sm.addr(input, vec1, vec2, options)
Tensor:addr(vec1, vec2, options)
sm.kron(a, b)
Tensor:kron(b)
sm.block_diag(tensors)
sm.inner(a, b)
Tensor:inner(b)
sm.ger(a, b)
Tensor:ger(b)
sm.mm(a, b)
Tensor:mm(b)
sm.mv(matrix, vector)
Tensor:mv(vector)
sm.bmm(a, b)
Tensor:bmm(b)
sm.linalg.cg(matrix, right_hand_side, options)
sm.cg(matrix, right_hand_side, options)
Tensor:cg(right_hand_side, options)
sm.linalg.bicgstab(matrix, right_hand_side, options)
sm.bicgstab(matrix, right_hand_side, options)
Tensor:bicgstab(right_hand_side, options)
sm.linalg.gmres(matrix, right_hand_side, options)
sm.gmres(matrix, right_hand_side, options)
Tensor:gmres(right_hand_side, options)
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
- `sm.linalg.trace(input, options)` sums the trailing matrix diagonal. It accepts
  a matrix `{n, n}` or a batched tensor `{..., n, n}`, returning a scalar or
  `{...}`; it supports autograd and JIT. Passing `{ offset = n }` extracts that
  offset diagonal (including rectangular trailing matrices via `linalg.diagonal`).
  Passing `{ dim1 = a, dim2 = b }` (provided together, distinct one-based axes;
  negative axes accepted) selects arbitrary matrix axes like `linalg.diagonal`.
- `sm.linalg.diag(input, offset)` mirrors `torch.diag`. A 1D vector embeds
  itself as a 2D matrix through traceable graph operations (autograd/JIT/ONNX);
  a 2D tensor
  extracts a diagonal or offset diagonal (`offset` defaults to `0`, positive is
  above the main diagonal, negative is below), handling rectangular matrices
  and empty diagonals. Extraction supports autograd and JIT.
- `sm.linalg.svd(input, options)` returns reduced `(U, S, Vh)` by default and supports optional boolean `full_matrices = true`, returning square `{..., rows, rows}` `U` and `{..., columns, columns}` `Vh` with the reduced singular-value vector; `sweeps` and `tol` remain supported.
- `sm.linalg.diag(input, offset)` vector-to-matrix expansion and
`sm.linalg.diag_embed(input, options)` use traceable pad/index/where graph
operations, so they support JIT and ONNX export in addition to autograd.
`sm.linalg.diag_embed(input, options)` embeds a vector `{..., n}` into a
batched matrix with optional `offset` (default `0`) and optional `dim1`/`dim2`
(provided together, distinct one-based output axes; negative axes count from the
end) selecting where the two matrix axes are placed. `sm.linalg.cross(left, right, options)` computes the 3D cross product along `options.dim` (default last axis; positive or negative one-based axis, or a numeric third argument). `sm.linalg.diagonal(input, options)` extracts a diagonal with optional `offset`; `options.dim1`/`options.dim2` (provided together, distinct one-based axes, negative axes accepted) select non-trailing axes and preserve remaining axes in order before the appended diagonal. `sm.linalg.diagflat(input, options)` flattens input and embeds it as a diagonal. `sm.linalg.svdvals(input, options)` returns SVD singular values, `sm.linalg.eigvalsh(input, options)` returns symmetric eigenvalues, and `sm.linalg.orth(input)` returns the reduced QR orthonormal basis. `sm.linalg.vector_norm(input, options)` computes `ord = 0`, any finite nonzero `ord` (including negative finite orders with NumPy's `(sum(abs(x)^ord))^(1/ord)` definition), `math.huge`, or `-math.huge` norms with optional `axis` (single one-based axis or dense array of unique axes; negative axes count from the end) and `keepdim`; `ord = 0` counts nonzeros. `sm.linalg.matrix_norm(input, options)` computes `"fro"`, `1`, `-1`, `2`, `-2`, `"nuc"`, `inf`, or `-inf` matrix norms with optional `keepdim` (retaining two size-one matrix axes when true) and optional `dim = { row_axis, col_axis }` for arbitrary distinct axes. `"nuc"` sums singular values while `2`/`-2` take the largest/smallest singular value via the SVD composition. `sm.linalg.cholesky_inverse(factor, options)` returns the inverse of a positive-definite matrix from its Cholesky factor (`options.upper = true` accepts an upper factor). It builds the identity from factor-derived one-based indices, so batched/reversed factor inputs are traceable through `sm.jit`, `sm.vmap`, autograd, and ONNX export without calling the eager `linalg.eye` constructor. Contiguous untracked CPU calls use a direct triangular-factor inverse backend with one output allocation; tracked, transform, non-contiguous, or CUDA calls use the differentiable composition path. `sm.linalg.polar(input)` returns unitary and Hermitian factors via SVD; `sm.linalg.vander(input, options)` builds Vandermonde matrices; `sm.linalg.matrix_exp(input, options)` computes the matrix exponential using
scaling-and-squaring with a Taylor polynomial. By default it computes the
scaling from the max absolute entry (eager-only). Passing non-negative exact
integer `options.scaling` (explicit power-of-two scaling) and optional
non-negative exact integer `options.degree` (Taylor terms, default `18`) makes
the operation traceable under autograd, JIT, `vmap`, and ONNX export. Automatic
scaling remains eager-only under `sm.jit`/ONNX; `sm.vmap` falls back to
per-example automatic scaling when `scaling` is omitted.
`sm.linalg.tensorinv(input, options)` reshapes a tensor by splitting the first
`ind` dimensions (default `2`) from the rest, inverts the resulting square
matrix, and returns the inverse with tail dimensions first. `options` accepts
`{ ind = n }` or a numeric shorthand and supports float32/float64 differences and
autograd through tensor reshaping. `sm.linalg.multi_dot(tensors)` multiplies
two or more matching two-dimensional matrices using optimal matrix-chain
parenthesization, preserving device/dtype and autograd.
`sm.linalg.outer(left, right)` forms the 1D outer product `{n, m}`.
- `sm.linalg.dot(left, right)` returns the 1D dot product scalar.

`outer` and `dot` require 1D tensors of matching device and dtype and support
autograd and JIT. `sm.linalg.vecdot(left, right, options)` multiplies equal-shape
float tensors and reduces along `options.axis` (default last axis), with optional
`options.keepdim`; `sm.linalg.matrix_transpose(input)` swaps the trailing two
axes of a rank-2-or-higher tensor. Both have top-level and Tensor-method aliases;
axis options accept negative one-based axes counting from the end.

`sm.linalg.cov(input, options)` estimates the covariance matrix of scalar, 1D, or
2D float32/float64 inputs whose rows are variables and columns are observations
(returning a scalar for scalar/1D input). `options` accepts non-negative exact
`correction` (default `1`), integer-dtype 1D `fweights`, and matching-float 1D
`aweights`, with PyTorch weighted covariance normalization and non-negative
weight validation. `sm.linalg.corrcoef(input)` normalizes covariance to the
Pearson correlation matrix and clips finite entries to `[-1, 1]`; both are
exposed as top-level and Tensor-method aliases and compose through JIT, vmap,
JVP/HVP, and ONNX export. Non-negative weight checks, total-weight positivity,
and non-finite weight validation run eagerly; captured graphs assume valid
weights and propagate arithmetic for the captured tensors.

## Factorizations and solves

`sm.linalg.cholesky(input, options)` returns the lower-triangular factor `L`
with `L * L^T = input` for a symmetric positive-definite matrix; pass
`{ upper = true }` to return the upper factor `U` with `U^T * U = input`. It
supports leading batch dimensions (`{..., n, n}`), autograd, and JIT replay. It reads the lower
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
leading batch dimensions are covered by NumPy-reference fixtures. Optional
`options.uplo = "L"` or `"U"` selects and mirrors only the lower or upper
triangle of the input before decomposition (matching NumPy/PyTorch `UPLO`);
omitting `uplo` preserves the backwards-compatible full-matrix symmetric
interpretation. `sm.linalg.eigvalsh` forwards the same options.

Cyclic-Jacobi rotation coefficients use a smooth equivalent formulation at
orthogonal columns, avoiding a non-differentiable zero mask; gradients of
`eigh`, `svd`, `pinv`, and `lstsq` through orthogonal rotation steps match
finite differences.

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

`sm.linalg.pinv(input, options)` computes the Moore-Penrose pseudoinverse of
`{..., m, n}` using the reduced SVD, returning `{..., n, m}`. Singular values
at or below the effective threshold are treated as zero. `rcond` defaults to
`1e-6` for float32 and `1e-12` for float64 and must be positive finite;
PyTorch/NumPy-style `rtol` (non-negative finite) is an alternative relative
threshold that cannot be combined with `rcond`; optional `atol` (non-negative
finite) raises the threshold to `max(largest_singular * relative, atol)`.
The options also pass `sweeps`/`tol` through to the SVD composition. Optional
`hermitian = true` requires a square matrix and computes the pseudoinverse via
`eigh` absolute eigenvalues, preserving eigenvalue signs in the inverse.
It supports batched leading dimensions, tall/wide/rank-deficient matrices,
autograd, and JIT replay. Contiguous untracked CPU calls with default SVD
controls use a direct eager SVD pseudoinverse backend (four allocations) while
tracked/transform/non-contiguous/custom-option paths retain the differentiable
composition.

`sm.linalg.matrix_power(input, exponent)` raises a square matrix to an exact
integer exponent (positive, zero, or negative via `inv`) using binary
exponentiation while preserving batch dimensions, dtype, autograd, and JIT
composition.

`sm.linalg.matrix_rank(input, options)` returns an int64 rank tensor using
SVD singular values above the effective threshold: `rcond` (positive finite,
default `1e-6` float32 / `1e-12` float64) or its non-negative finite alias
`rtol` (mutually exclusive), optionally combined with non-negative finite
`atol` as `max(largest_singular * relative, atol)`; `rtol = 0`/`atol = 0`
still excludes exact zero singular values. Optional `hermitian = true` requires
a square matrix and computes the rank from absolute eigenvalues using
`eigh`/`eigvalsh` instead of SVD. `sm.linalg.cond(input, options)`
returns the 2-norm condition number by default (infinity for rank-deficient
matrices). `options.p` selects `2`, `-2` (reciprocal 2-norm), `1`, `-1`,
`inf`, `-inf`, `"fro"`, or `"nuc"`; non-2 orders require a square matrix and
compute `norm(A, p) * norm(inv(A), p)` like NumPy. `sweeps`/`tol` apply to the
`2`/`-2` SVD path; batched leading dimensions are supported.

`sm.linalg.qr(input, options)` computes a Householder QR decomposition of
`{..., m, n}`. The default `mode = "reduced"` returns `Q` (`{..., m, k}`) and
upper-triangular `R` (`{..., k, n}`); `mode = "complete"` returns `Q`
(`{..., m, m}`) and `R` (`{..., m, n}`); `mode = "r"` returns an empty `{0}`
`Q` tensor and the reduced `R`, and is traceable under autograd, JIT, and ONNX
export. R entries below the diagonal are exactly zero. Sign conventions follow
Householder factorization rather than matching another library bit-for-bit.

`sm.linalg.lu(input)` computes a partial-pivoting LU factorization for
`{..., rows, columns}` float32/float64 matrices and returns `P, L, U` such that
`P @ L @ U = input`, with `P` a `{..., rows, rows}` permutation, `L` a unit
lower-triangular `{..., rows, k}` matrix, and `U` an upper-triangular
`{..., k, columns}` matrix (`k = min(rows, columns)`). It supports batched
inputs, autograd, vmap, JIT, and ONNX export; singular matrices raise an error.
Contiguous untracked CPU calls use a direct partial-pivoting CPU backend, with
composition fallback for tracked/transform/CUDA/non-contiguous inputs.
`sm.lu` and `Tensor:lu()` are aliases.

`sm.linalg.lu_solve(P, L, U, right_hand_side, options)` solves a square linear
system from a factorization produced by `linalg.lu`, computing
`U^{-1} L^{-1} P^T b` through unit-lower and upper triangular solves. `P`, `L`,
and `U` must be matching square float32/float64 tensors sharing batch shape,
device, and dtype; `right_hand_side` may be a vector or matrix with matching
batch dimensions. Pass `options = { transpose = true }` to solve
`A^T x = b` using `P @ L @ U` (`U^T`, `L^T`, then `P`). `options` rejects
unknown keys and non-boolean `transpose`. Contiguous untracked CPU calls use a
direct one-result-allocation solver (including transposed, batched, shared-RHS,
and right-aligned broadcast-RHS solves); tracked, transform, non-contiguous,
non-finite, and CUDA calls use the differentiable composition path.
`sm.lu_solve` is a top-level alias.

`sm.linalg.lstsq(matrix, right_hand_side, options)` returns the minimum-norm
least-squares solution `pinv(matrix) * right_hand_side` for vector or matrix
right-hand sides, with matching batch dimensions and pinv options
(`rcond`/`rtol`/`atol`/`hermitian`/`sweeps`/`tol`). It also accepts
`options.refine` (default `0`, non-negative exact integer), applying residual
correction `x <- x + pinv(A) * (b - A * x)` for each step while preserving
differentiability and JIT traceability. Contiguous untracked CPU calls with
`rows >= columns` and no non-refine options use a direct Householder QR
backend when the matrix is well-conditioned, reusing the QR reflectors and
triangular factor for refined solves in one result allocation; rank-deficient,
wide, non-finite, or option-bearing inputs fall back to SVD/pinv.

`sm.linalg.solve_triangular(matrix, right_hand_side, options)` solves a
triangular system (`upper` defaults `true`; `unitriangular` defaults `false`;
`left` defaults `true`). Left solves accept vector or matrix right-hand sides.
With `left = false`, the right-hand side has shape `{..., rows, n}` and the
result solves `X * matrix = right_hand_side`. Leading right-hand-side batch
axes right-align and broadcast against the matrix batch axes. A shared matrix
of shape `{rows, n}` broadcasts across the whole batch. Contiguous untracked
CPU left solves use direct forward or back substitution, including shared or
broadcast vector/matrix right-hand sides in one result allocation; right solves
with right-aligned broadcast batch shapes also use direct CPU substitution into
one result allocation. Tracked/transformed/CUDA solves use the composition
path, which supports gradients and JIT.

`sm.linalg.slogdet(matrix)` returns `sign` and `log(abs(det))` tensors with the
matrix batch shape; singular matrices return `sign = 0` and `logabs = -inf`,
and eager CPU calls use a stable LU path while transformed/CUDA calls use the
differentiable determinant fallback.

`sm.linalg.solve(matrix, right_hand_side, options)` solves `matrix * x = right_hand_side`
using Gaussian elimination with partial pivoting. Pass
`options = { refine = n }` (default `0`, a non-negative exact integer) to apply
`n` iterative-refinement steps: each step recomputes the residual
`rhs - matrix * solution` and adds the correction. Contiguous untracked CPU
calls factor once and perform all refinements in one result allocation;
contiguous untracked CPU calls with shared or broadcast right-hand sides also
use the direct solver with a single output allocation. Other calls use the
fresh-solve differentiable composition path while retaining gradients and JIT
traceability. `options` rejects unknown keys and
non-integer/non-integer-out-of-range `refine` values. The matrix has shape
`{n, n}` or batched shape `{..., n, n}`. The right-hand side is a vector
`{..., n}` or matrix `{..., n, k}`; leading batch dimensions right-align and
broadcast (dimensions equal to `1` or omitted) to the matrix batch dimensions,
so batched solves produce `{..., n}` or `{..., n, k}`. Matrix and right-hand
side must share device and dtype. A singular matrix raises an error.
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


Top-level aliases `sm.qr`, `sm.cholesky`, `sm.solve`, `sm.inv`, `sm.det`,
`sm.pinv`, `sm.svd`, `sm.eigh`, `sm.lstsq`, `sm.matrix_rank`, `sm.cond`,
`sm.svdvals`, `sm.eigvalsh`, `sm.orth`, `sm.matrix_power`, `sm.matrix_exp`,
`sm.matrix_norm`, `sm.vector_norm`, `sm.cholesky_solve`, `sm.solve_triangular`,
`sm.cholesky_inverse`, `sm.slogdet`, `sm.vander`, `sm.polar`, `sm.tensorinv`,
`sm.multi_dot`, `sm.diagonal`, and `sm.diagflat` forward to the corresponding
`sm.linalg` operations.


Tensor methods forward to the corresponding linear-algebra helpers with the
tensor as the first argument.


```lua
sm.addmm(input, mat1, mat2, options)
Tensor:addmm(mat1, mat2, options)
sm.addmv(input, mat, vec, options)
Tensor:addmv(mat, vec, options)
sm.addbmm(input, batch1, batch2, options)
Tensor:addbmm(batch1, batch2, options)
sm.cdist(x1, x2, options)
Tensor:cdist(x2, options)
sm.tensordot(a, b, axes)
Tensor:tensordot(b, axes)
```

`addmm`, `addmv`, and `addbmm` compute `beta * input + alpha * cream`
scaled products (`alpha`/`beta` default to `1`) using rank-2 matrices,
rank-2-by-rank-1 matrix-vector products, and summed rank-3 batched matrix
products respectively. `cdist` computes pairwise distances over rank-3
`{batch, rows, features}` tensors with `p` defaulting to `2` (positive finite
or infinity supported) and promotes BF16 inputs to FP32 before rounding the
result back. `tensordot` contracts matching axes using an integer suffix/prefix
count (default `2`) or explicit `{left_axes, right_axes}` arrays, supports
negative axes, and preserves autograd/BF16 fallback behavior.


`addr` adds `beta * input` and `alpha * outer(vec1, vec2)` with rank-1
vectors and validated finite coefficients. `kron` computes the Kronecker
product for same-rank tensors, preserving shape products and BF16 rounding.


`sm.block_diag(tensors)` assembles a dense array of rank-2 tensors into a
single block-diagonal matrix using differentiable zero padding and
concatenation, validating shared dtype/device and allocation bounds. It uses
traceable expansion/sum/concat operations and supports autograd, JIT, `vmap`,
and ONNX export.


`inner` contracts the final dimensions of two tensors, `ger` computes the outer
product of rank-1 vectors, and `mm`/`mv`/`bmm` are validated rank-2, rank-2
by rank-1, and rank-3 batched matrix-product shortcuts.


`sm.linalg.cg(matrix, right_hand_side, options)` solves symmetric
positive-definite systems with eager conjugate gradient iterations. `matrix`
may be a 2D square matrix, a batched matrix `{..., n, n}`, or a **matrix-free
operator** callable `apply(x)` receiving a vector tensor `{n}` and returning a
tensor of the same shape, dtype, and device. For a tensor `matrix`,
`right_hand_side` may be a vector `{..., n}` or matrix `{..., n, k}` whose
leading batch axes right-align and broadcast to the matrix batch dimensions
(vector right-hand sides may omit batch axes; shared matrix right-hand sides
use explicit size-1 leading batch axes). Matrix-free operators accept only a
vector `{n}` or 2D matrix `{n, k}` right-hand side (matrix columns are solved
by calling the operator with one `{n}` vector at a time); batched right-hand
sides require a tensor matrix. It returns the solution (same vector/matrix
shape convention), the maximum iteration count across solved systems, and the
maximum final residual norm. Options accept `max_iterations` (default
`max(1, 4*n)`), `tolerance` (relative residual threshold, default `1e-6`),
`x0` (optional initial-guess vector/matrix matching the right-hand-side shape
and allowing the same batch broadcasting; warm starts return zero iterations
when already converged), and `preconditioner` (`"jacobi"` diagonal inverse or a
callable `M^{-1}(r)` applied to each system vector). Jacobi requires a tensor
matrix with positive finite diagonal entries; callable preconditioners are
validated for shape, device, dtype, and positive-definite inner product.
Matrix-free operator results are validated for tensor type, matching shape,
and shared right-hand-side dtype/device. Inputs must be float32/float64 on the
same device; JIT capture and replay are rejected.

`sm.linalg.bicgstab(matrix, right_hand_side, options)` solves a general
(non-symmetric) square system with eager BiCGSTAB iterations. `matrix` may be a
2D square matrix, a batched `{..., n, n}` matrix, or a matrix-free operator
callable `apply(x)` following the same vector-contract, validation, and
single-vector/2D-RHS restriction as `sm.linalg.cg`. For a tensor matrix,
`right_hand_side` may be a vector `{..., n}` or matrix `{..., n, k}` with
right-aligned/broadcast batch axes (shared vector RHS may omit batch axes;
shared matrix RHS uses explicit size-1 leading batch axes). It returns the
solution, maximum iteration count, and maximum final residual norm across
systems. Options accept `max_iterations` (default `max(1, 4*n)`), `tolerance`
(relative residual threshold, default `1e-6`), `x0` (optional matching initial
guess with the same broadcasting rules), and `preconditioner` (`"jacobi"`
diagonal inverse or a callable `M^{-1}(r)` applied to each system vector).
Jacobi requires a tensor matrix with nonzero finite diagonal entries; breakdowns
on zero/non-finite inner products or recurrences raise an explicit
`linalg.bicgstab breakdown` error. Inputs must be float32/float64 on the same
device; JIT capture and replay are rejected. The final residual norm is
computed from `b - A*x` in the original units.

`sm.linalg.svdvals` and `sm.linalg.eigvalsh` use direct eager CPU
values-only Householder/Jacobi/QL paths for contiguous untracked inputs (small
Jacobi and large Gram/Householder paths) and fall back to the full
differentiable `svd`/`eigh` composition for CUDA, tracked, transformed, or
fallback inputs. Both direct paths scale each matrix internally and return
values in the original units.

`sm.linalg.gmres(matrix, right_hand_side, options)` solves a general square
system with restarted GMRES using right preconditioning and eager residual
minimization. `matrix` may be 2D, batched `{..., n, n}`, or a matrix-free
operator callable `apply(x)` with the same contract and RHS restrictions as the
other iterative solvers. For a tensor matrix, `right_hand_side` may be a vector
or matrix with the same right-aligned/broadcast batch rules as
`sm.linalg.bicgstab`. It returns the solution, maximum iteration count, and
maximum final residual norm across systems. Options accept `max_iterations`
(default `max(1, 4*n)` total Arnoldi iterations), `restart` (default
`min(n, 20)`, positive exact integer with an effective maximum of `n`),
`tolerance` (relative residual threshold, default `1e-6`), `x0` (optional
matching initial guess with the same broadcasting rules), and `preconditioner`
(`"jacobi"` diagonal inverse or a callable `M^{-1}(r)` applied to each system
vector).
Jacobi requires a tensor matrix with nonzero finite diagonal entries; a zero
Hessenberg diagonal raises `linalg.gmres breakdown: singular Hessenberg
matrix`. Inputs must be float32/float64 on the same device; JIT capture and
replay are rejected.
The BiCGSTAB and GMRES iteration coefficients are detached scalars. Autograd
can follow the tensor operations with those coefficients held fixed. For
derivatives of the solution with respect to the matrix, use
`sm.linalg.solve` where a dense factorization fits.

When `SNOWMOON_OPENBLAS` names a compatible 32-bit-integer-ABI OpenBLAS
library, contiguous untracked CPU direct paths use OpenBLAS LAPACK for
`linalg.solve`/`inv`/`det`/`slogdet`, `linalg.cholesky`/`cholesky_solve` (with
zero refinement steps), `linalg.qr`, `linalg.svd`/`svdvals`,
`linalg.eigh`/`eigvalsh`, `linalg.lstsq` (zero refinement), `linalg.lu`, and
`linalg.solve_triangular` left/right paths in float32 and float64; optional
CBLAS level-1 `dot`/`nrm2`/`asum` fast paths accelerate contiguous untracked
CPU `linalg.dot`, `linalg.vecdot`, full/axis-last `linalg.vector_norm`, and
Frobenius `linalg.matrix_norm`,
falling back
to the bundled Lua implementations when the library is absent, inputs are
non-finite, or transformed/tracked paths require composition.

For contiguous untracked CPU inputs, `sm.linalg.cholesky_solve(matrix, rhs)`
takes a direct eager path that factors `matrix` and solves vector/matrix right-hand
sides into one output allocation (batched, shared/broadcast right-hand sides,
float32/float64, including `upper = true`, which factors the same lower Cholesky
factor and transposes it for the upper-factor path). Tracked, transformed,
non-contiguous, and CUDA calls use the differentiable composition path. Pass `options.refine = N` (a
non-negative exact integer) to perform N iterative refinement steps while
reusing the factorization; refined direct CPU solves also use one result
allocation, and transformed/tracked/CUDA calls preserve gradients/JIT.
