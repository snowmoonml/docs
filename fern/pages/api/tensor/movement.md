---
title: "Tensor movement and indexing"
---

```lua
sm.roll(input, shift, axis)
sm.flip(input, axes)
sm.fliplr(input)
sm.flipud(input)
sm.index_select(input, axis, indices)
sm.repeat_interleave(input, repeats, axis)
sm.meshgrid(first, second, ...)
sm.tril(input, diagonal)
sm.triu(input, diagonal)
sm.masked_select(input, mask)
sm.searchsorted(sorted_sequence, values, options)
sm.bucketize(input, boundaries, options)
sm.rot90(input, k, dims)
Tensor:rot90(k, dims)
sm.tril_indices(rows, columns, options)
sm.triu_indices(rows, columns, options)
sm.cartesian_prod(...)
sm.take(input, indices)
Tensor:take(indices)
Tensor:bucketize(boundaries, options)
sm.one_hot(indices, num_classes, options)
sm.bincount(input, options)
sm.movedim(input, source, destination)
sm.moveaxis(input, source, destination)
sm.swapaxes(input, first, second)
sm.swapdims(input, first, second)
sm.tile(input, repeats)
sm.unbind(input, axis)
Tensor:tile(repeats)
Tensor:unbind(axis)
Tensor:movedim(source, destination)
Tensor:moveaxis(source, destination)
Tensor:swapaxes(first, second)
Tensor:swapdims(first, second)
Tensor:roll(shift, axis)
Tensor:flip(axes)
Tensor:fliplr()
Tensor:flipud()
Tensor:index_select(axis, indices)
Tensor:repeat_interleave(repeats, axis)
Tensor:tril(diagonal)
Tensor:triu(diagonal)
Tensor:masked_select(mask)
Tensor:searchsorted(values, options)
Tensor:one_hot(num_classes, options)
Tensor:bincount(options)
```

Composite movement/indexing operations implemented from Snowmoon's standard
slice/concat/reshape/expand/gather primitives, so gradients, `sm.jit` capture,
CPU, and CUDA follow the existing operator paths.

- `roll(input, shift, axis)` — exact-integer circular shift; a negative shift
  rotates backward. `axis = nil` flattens the tensor, rotates the flat buffer,
  and restores the original shape. `axis` may be a dense integer array paired
  with either a scalar or equal-length shift array. Zero shifts and zero-size
  axes return a copy preserving dtype/device.
- `flip(input, axes)` — reverses one or more axes (integer or dense integer
  array); `axes = nil` reverses every axis. Works for floating, integer, and
  boolean tensors and returns a new tensor preserving dtype/device.
- `index_select(input, axis, indices)` — selects positions along `axis` using a
  one-based dense 1D `int32`/`int64` index tensor on the input device, producing
  the shape of `input` with `axis` replaced by `#indices`. Out-of-range indices
  are rejected by the shared gather bounds check.
- `repeat_interleave(input, repeats, axis)` — consecutively repeats each slice
  `repeats` times along `axis`; `axis = nil` flattens the result, matching
  PyTorch/NumPy/JAX semantics. `repeats` is a nonnegative exact integer
  (`0` produces an empty axis). Returned tensors preserve dtype/device.
- `meshgrid(first, second, ..., options)` — expands one or more 1D tensors into
  coordinate grids. `options.indexing` accepts `"ij"` (default, matching
  PyTorch's tensor-grid convention) or `"xy"` (matching NumPy/JAX default
  grid-eye ordering, requires at least two inputs; swaps the first two grid
  axes). Results are expanded views of the inputs on their devices.
- `tril(input, diagonal)` / `triu(input, diagonal)` — lower/upper triangular
  selection over the trailing `{rows, columns}` matrix axes (arbitrary batch
  prefix supported). `diagonal` defaults to `0` (main diagonal) and accepts
  negative/positive exact integer offsets; entries outside the selected
  triangle are zero (`false` for bool dtypes). Non-contiguous inputs are made
  contiguous for reshaping, and outputs preserve dtype/device/shape with
  slice/pad/concat gradients and `sm.jit` capture.
- `masked_select(input, mask)` — boolean-indexing selection returning a dense
  1D tensor of elements where the boolean `mask` is true, in row-major order.
  The mask must be boolean, on the input device, and broadcastable to the input
  shape (leading singleton dimensions and standard broadcasting are supported).
  Gradients flow through the selected values (scatter-add into the flattened
  input); scalar inputs and empty selections are supported. Because the output
  length is data-dependent, `masked_select` is eager-only (it uses dynamic
  `nonzero` and is unavailable inside `sm.jit` capture; pass a capacity to
  `nonzero` for JIT-compatible coordinate extraction).
- `searchsorted(sorted_sequence, values, options)` — vectorized binary-search
  insertion positions for a 1D sorted sequence against arbitrary-shape `values`
  of the same dtype/device. Uses `side = "left"` by default (index of the first
  equal element) or `"right"` (index after equal elements); the `right`
  boolean option is an alias and cannot be combined with `side`. Optional
  `sorter` accepts a 1D `int32`/`int64` tensor of one-based indices (length
  matching the sequence) that sorts the sequence, mirroring NumPy/PyTorch
  searchsorted semantics. Returns `int64` indices shaped like `values`.
  **Divergence:** Snowmoon returns **one-based insertion slots** in
  `1..N+1` (consistent with one-based indices elsewhere in the engine), while
  NumPy/PyTorch/JAX return zero-based `0..N`. Empty sequences, empty value
  tensors, scalar values, duplicate values, and non-contiguous inputs are
  supported; outputs are non-differentiable. The composite is implemented over
  comparisons/casts/reductions and supports `sm.jit` capture and CPU/CUDA.
- `one_hot(indices, num_classes, options)` — builds a one-hot tensor over the
  trailing class axis for an `int32`/`int64` index tensor (arbitrary shape,
  including scalars and empty tensors). Classes are **one-based**
  (`1..num_classes`); `num_classes` must be a positive exact integer. Options
  accept `dtype = "float32"` (default) or any supported castable dtype
  (`float16`/`bfloat16`/`float64`/`int32`/`int64`/`bool`). Out-of-range class
  indices produce all-zero rows (JAX/TensorFlow-style; divergence from
  PyTorch's strict error). Implemented from casts, `cumsum`, and equality so it
  is non-differentiable and supports `sm.jit` and CPU/CUDA.
- `bincount(input, options)` — counts occurrences of positive one-based bin
  indices in a 1D `int32`/`int64` tensor. `options.minlength` (default `0`)
  pads the output to at least that length; output length is
  `max(max_bin, minlength)`. Without weights, returns `int64` counts. With
  `options.weights` (1D floating tensor matching input shape and device),
  returns weighted sums preserving the weights dtype (`float16` accumulates in
  `float32` then casts back; `bfloat16` and `float64` are supported), and
  gradients flow to the weights through `scatter_add`. **Divergence:** bins are
  one-based (`>= 1`) and output position `k` counts bin `k`, whereas
  NumPy/PyTorch/JAX use zero-based bin indices; weighted NumPy `bincount`
  promotes to `float64`, while Snowmoon preserves the weights dtype (PyTorch/JAX
  style). `options.length`, when provided, fixes the exact output length
  (padded with zeros; must be at least `minlength`, and eager validation requires
  every bin `<= length`). With `options.length`, counting uses `one_hot` +
  `sum` and supports `sm.jit`, `sm.vmap`, and ONNX export, including gradients
  through weighted bins. Empty inputs return length `0` or `minlength`; invalid/low/non-integer
  bins and invalid weights fail atomically. Without `options.length`, output
  length depends on input values and `bincount` remains eager-only.

Non-contiguous views (transposes, strided selection, expanded/singleton axes)
are handled by materializing contiguous sources where a composite requires
reshaping (`index_select` indices, `repeat_interleave` inputs, `meshgrid`
inputs, `searchsorted` sorters/values/sequences, and triangular inputs);
gradients propagate through these contiguous copies to the original views.
Negative and zero index values are rejected consistently (one-based bounds)
for `gather`, `take_along_axis`, `index_select`, `scatter`, `scatter_add`, and
embedding lookups without mutating inputs or outputs.

Reference values in `tests/fixtures/movement_ops.lua`,
`tests/fixtures/triangular_ops.lua`, `tests/fixtures/masked_select.lua`,
`tests/fixtures/searchsorted.lua`, `tests/fixtures/one_hot.lua`,
`tests/fixtures/bincount.lua`, and
`tests/fixtures/noncontiguous_movement.lua` were generated with NumPy 2.5.4
`roll`/`flip`/`take`/`repeat`/`meshgrid`/`tril`/`triu`/boolean indexing/`searchsorted`/`one_hot`/`bincount` and non-contiguous view edge cases (axes/indices
converted to Snowmoon's one-based convention). `tests/ops/movement_test.lua`
verifies fixture parity, tensor methods, non-contiguous views, integer/bool
dtypes, zero-repeat shapes, gradients, `sm.jit`, validation, and CPU/CUDA/Modal
coverage.

`sm.movedim(input, source, destination)` (alias `moveaxis`) moves one or more
dimensions to destination positions, accepting integer or dense axis arrays.
`sm.swapaxes(input, first, second)` (alias `swapdims`) swaps two axes. Both
return differentiable views and support negative one-based axes.

`sm.fliplr(input)` mirrors the final axis; `sm.flipud(input)` mirrors the
second-to-last axis and requires rank at least two.


`sm.tile(input, repeats)` repeats tensor data along each axis; `repeats` is a
non-negative exact integer applied to all axes or a dense per-axis array.
`sm.unbind(input, axis)` returns a dense array of slices removing the selected
axis (default final axis, supporting negative one-based axes).


`rot90` rotates by quarter turns in the plane of `dims` (default final two
axes, negative axes allowed), using transpose and flip composition with
autograd support. `tril_indices` and `triu_indices` return one-based `{2, n}`
index tensors with `offset`, `dtype` (`int32`/`int64`), and `device` options.
`cartesian_prod` accepts one or more 1D tensors sharing dtype/device and returns
the row-major Cartesian product with shape `{total, count}`.


`take` gathers elements from the flattened input using one-based int32/int64
indices and returns the index tensor's shape, preserving gradients to the input.
