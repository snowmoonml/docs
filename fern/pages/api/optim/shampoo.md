---
title: "sm.optim.Shampoo"
---

```lua
sm.optim.Shampoo(parameters, options)
```

Creates the classic single-device root-inverse Shampoo optimizer with
Kronecker-factored preconditioners, optional dimension blocking,
dimension-normalized and trace-scaled factors, per-order/dimension inverse
exponent overrides, optional small-dimension merging, exponential
gradient/factor averaging, bias correction, L2/decoupled/corrected/independent
weight decay, gradient filtering, and optional norm-grafted
SGD/AdaGrad/RMSprop/Adam directions. The implementation follows Meta's
`DistributedShampoo` classic `RootInvShampoo` single-device behavior with
unpacked factors by default (preserving parameter axes; no merging unless
`target_parameter_dimensionality` is set).

## Options

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `0.01` | Learning rate; finite and non-negative. |
| `beta1` | `0.9` | First-moment filter decay for the gradient, in `[0, 1)`. Set `0` to disable gradient filtering. |
| `beta2` | `1.0` | Kronecker-factor exponential average decay, in `[0, 1]`. `1.0` gives AdaGrad-style accumulation; values below `1` use weighting `1 - beta2` with optional bias correction. |
| `beta3` | `-1` | Gradient-filter output interpolation factor. `-1` follows `beta1`; otherwise must be in `[0, 1)`. `beta3 = beta1` gives standard EMA filtering; a different value filters the current gradient with `beta3` while updating the state with `beta1`. |
| `epsilon` | `1e-12` | Positive damping added before factor eigendecomposition and used to clamp tiny/negative eigenvalues. For FP32 workloads choose a value representable relative to factor magnitudes (for example `1e-4` to `1e-8`), because extremely small values can be absorbed by FP32 rounding on rank-deficient early factors. |
| `weight_decay` | `0` | Finite non-negative weight-decay coefficient. |
| `weight_decay_type` | `"decoupled"` | `"l2"` adds `weight_decay * parameter` to the gradient before factor/preconditioner computation; `"decoupled"` adds `weight_decay * parameter` to the preconditioned search direction; `"corrected"` scales that decoupled coefficient by `lr / peak_lr`; `"independent"` divides it by `peak_lr`. Case-insensitive. |
| `peak_lr` | `lr` | Peak learning rate used by `"corrected"`/`"independent"` decay; finite non-negative, and positive when either decay type is selected. `false` selects the optimizer's initial `lr`. |
| `max_preconditioner_dim` | `1024` | Positive integer. Any parameter dimension larger than this is split into chunks of at most this size along every dimension, producing block tensors with factors per block dimension. Blocks are ordered lexicographically by dimension chunk ranges; also acts as the merge threshold for `target_parameter_dimensionality`. |
| `use_dimension_normalization` | `false` | Divide each block dimension's outer-product factor update by the product of all contracted dimensions (all block dimensions except that one), matching Meta `DistributedShampoo`. |
| `use_trace_scaling` | `false` | Normalize each bias-corrected factor matrix by `max(trace(F), epsilon)^(-trace_scaling_exponent)` before computing its inverse root. |
| `trace_scaling_exponent` | `0.5` | Finite exponent in `(0, 1]` when `use_trace_scaling` is enabled (`0.5` gives `1/sqrt(trace)`). |
| `inverse_exponent_override` | `{}` | Per-order override table: keys are positive block/order ranks; values are either a single non-negative exponent or a table mapping one-based dimensions `1..order` to non-negative exponents. `0` skips preconditioning along that dimension and omits its factor. Unspecified dimensions use `1/(2*max(order,1))`. Cannot be combined with `inverse_exponent`. **Divergence:** Meta uses zero-based dimensions; Snowmoon uses one-based dimensions. |
| `target_parameter_dimensionality` | `false` | `false` preserves parameter axes. A positive integer squeezes size-1 dimensions and merges adjacent dimensions in reverse order whenever the product is at most `max_preconditioner_dim` until the target rank is reached, matching Meta `merge_small_dims`; updates are reshaped back to the original parameter shape. |
| `precondition_frequency` | `1` | Positive integer. Controls how often inverse-root factors are recomputed after preconditioning starts. Factors are still accumulated every step; cached inverse factors are reused between recomputations (initially identity matrices). |
| `start_preconditioning_step` | `-1` | `-1` means `precondition_frequency`. An explicit positive integer must be at least `precondition_frequency`. Amortized inverse-root computation runs on this step and on every multiple of `precondition_frequency` strictly after it. |
| `use_bias_correction` | `true` | Applies `1 - beta2^step` and `1 - beta3 * beta1^(step - 1)` bias corrections when applicable. |
| `inverse_exponent` | `false` | `false` uses classic `1 / (2 * order)` for each block of rank `order`; a positive finite number overrides the inverse-root exponent for all dimensions. |
| `grafting` | `"none"` | Preconditioner grafting mode: `"none"`, `"sgd"`, `"adagrad"`, `"rmsprop"`, or `"adam"`. Case-insensitive. |
| `grafting_epsilon` | `1e-10` | Positive denominator epsilon for AdaGrad/RMSprop/Adam grafting. |
| `grafting_beta2` | `0.999` | Second-moment decay for RMSprop/Adam grafting, in `(0, 1]`. AdaGrad grafting always accumulates with decay `1`. |

Unknown options and invalid ranges are rejected. `step(learning_rate)`
overrides `lr` for groups that inherit the optimizer default without mutating
saved settings.

## Update behavior

For each active parameter:

- Parameters are dense `float32`/`float64` tensors. With
  `target_parameter_dimensionality` enabled, the effective block shape is
  obtained by Meta's reverse-order dimension merging before factor allocation
  and updates; gradients/parameters are reshaped into that effective shape and
  deltas reshape back afterward. A block's Kronecker factor for dimension `k`
  is the outer product of the block gradient contracted over all other
  dimensions, optionally divided by the product of those contracted dimensions
  when `use_dimension_normalization` is enabled. Factors are updated from the
  raw (post-L2-decay) gradient using `beta2`, weighting `1` when `beta2 = 1`
  and `1 - beta2` otherwise. Bias-corrected factors are divided by
  `1 - beta2^step` before inverse-root computation.
- At an amortized computation step, each active factor matrix `F` (after
  optional trace scaling `F * max(trace(F), epsilon)^(-exponent)`) produces
  its inverse root `(F + epsilon * I)^(-1 / root)` using symmetric
  eigendecomposition (`sm.linalg.eigh`), clamping the minimum shifted
  eigenvalue to `epsilon`. The default root is `2 * order` (`order` is the
  block rank); per-order/dimension `inverse_exponent_override` or scalar
  `inverse_exponent` selects dimension-specific roots (zero skips that factor
  and dimension). The resulting inverse factors are cached until the next
  amortized computation; before the first computation, identity factors are
  used. Absent/zero-exponent dimensions leave the corresponding axis
  untouched during preconditioning.
- The filtered gradient is computed from `beta1`/`beta3` with optional bias
  correction. Preconditioning contracts the block tensor's leading axis with
  each inverse factor in order, equivalent to applying
  `L_1^(-1/root) ... L_k^(-1/root)` along each dimension.
- With grafting enabled, the graft second moment is accumulated from raw
  gradients: SGD uses the filtered gradient directly, AdaGrad accumulates
  squared gradients with weight `1`, RMSprop uses `grafting_beta2` without bias
  correction, and Adam uses `grafting_beta2` with bias correction. Before
  `start_preconditioning_step`, the grafted direction is used directly. Once
  Shampoo preconditioning starts, the Shampoo direction is rescaled per block by
  `||grafting_direction|| / (||shampoo_direction|| + 1e-16)`.
- Decoupled weight decay adds `weight_decay * parameter` to the assembled
  search direction; corrected decay adds `(weight_decay * lr / peak_lr) *
  parameter`; independent decay adds `(weight_decay / peak_lr) * parameter`;
  the resulting update is `parameter -= lr * search_direction`. L2 decay adds
  `weight_decay * parameter` to the gradient before filtering/preconditioning.
- Parameters without a gradient are skipped and keep their previous state and
  step. Snowmoon tracks `step` per parameter (consistent with its other
  optimizers); Meta `DistributedShampoo` tracks a group-level step, which is
  equivalent when all parameters in a group receive gradients each step.

Each parameter state stores `step`, `factor_matrices`, `inv_factor_matrices`,
and optionally `filtered_grad` (when `beta1 > 0`) and `graft_second_moment`
(for AdaGrad/RMSprop/Adam grafting). `factor_matrices` and
`inv_factor_matrices` are dense arrays with one matrix per preconditioned block
dimension (dimensions with exponent `0` are omitted) in block-major,
selected-dimension-major order; each matrix has shape `{dim, dim}` and the
parameter's dtype. `filtered_grad` and `graft_second_moment` have the full
parameter shape. State dictionaries, `load_state_dict`, parameter groups, and
named checkpoints preserve and validate this nested tensor-list structure.

## Cost and scope

Matrix inverse roots cost `O(d^3)` per factor matrix and are amortized by
`precondition_frequency`; factor storage is `O(sum d_k^2)` per block. The
implementation uses exact eigendecomposition rather than approximate root
iterations, and requires `sm.linalg.eigh` support on the parameter device. The
test suite compares CPU and CUDA trajectories, factor matrices, blocking,
inverse-exponent override, gradient filtering, grafting, float64 state, groups,
checkpoint restore, and the Meta `DistributedShampoo` advanced root-inverse
config fixtures (trace scaling, dimension normalization, per-order/dimension
overrides, corrected/independent decay, and target dimensionality merging)
against Meta `DistributedShampoo` commit `2837ffc` under PyTorch 2.16.0.

Not bundled: distributed/multi-node Shampoo, eigenvalue-corrected/SOAP and
KL-Shampoo, spectral/sign-descent modes, iterate averaging (GPA/schedule-free/
classic momentum), packed symmetric factor storage, dropped weighting factor on
g2square, low-precision factor states, and alternative root solvers (Newton,
Newton-Schulz, QR/eigendecomposition policy configuration). Meta's defaults
also differ from Snowmoon's single `grafting_beta2` option for RMSprop grafting
(`0.99` in Meta versus the explicit option value here).

```lua
local sm = require("snowmoon")
local weight = sm.tensor({ 1.25, -0.75, 0.5 }, { 3 }):requires_grad_()
local optimizer = sm.optim.Shampoo({ weight }, {
    lr = 0.02, epsilon = 1e-4, precondition_frequency = 1,
})
optimizer:step_with_grads({ sm.tensor({ 0.3, -0.01, 1.4 }, { 3 }) })
print(("%.5f %.5f %.5f"):format(weight:get(1), weight:get(2), weight:get(3)))
```

```text
1.24581 -0.74986 0.48044
```
