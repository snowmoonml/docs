---
title: "Value and gradient, JVP, and vmap"
---

```lua
sm.value_and_grad(fn, options)
sm.jvp(fn, primals, tangents)
sm.vmap(fn, options)
```

`sm.grad(fn, options)` differentiates scalar losses and supports `argnums` like
`value_and_grad`, returning only the selected gradients in order.

`value_and_grad` returns a callable. A call returns the scalar loss and a
dense array of gradients, without accumulating into tensor `.grad` fields.
By default it differentiates all tensor arguments. Set `argnums` to one
one-based position or a nonempty list of distinct positions. Unused
differentiated inputs yield zero gradients. Set `has_aux = true` to return
the objective's second result as the third return.

`jvp` returns the primal result and its directional derivative from one
evaluation. Give matching lists of inputs and tangent tensors. Active
tangents match the primal's shape, device, and floating dtype. Use `false`
for fixed inputs. Multiple tensor results return two lists in return order.
Unsupported forward derivative rules raise when an active tangent reaches
them. Forward rules cover linear unfold/fold paths used by 1D/3D convolutions
and transposed convolutions, average 2D/3D/adaptive pooling, and total-axis
`mean`/`sum`/`var`/`std` reductions with `keepdim`; CTC loss forward-mode
uses its exact logit derivative; max-pooling `jvp` is explicitly rejected as
non-linear. `sm.custom_gradient` and
`sm.register_op` accept an explicit `jvp` callback for custom forward rules;
operators without one reject active tangents explicitly. Higher-order reverse mode and mixed
forward-over-reverse Hessian-vector products are supported through `var`/`std`
backward rules (including axes, keepdim, and correction/zero-variance cases)
through `embedding_lookup` / its differentiable transpose adjoint (including
zero-padding index 0), through overwrite `scatter` via a differentiable
zeroed-input/scatter-adjoint rule, and through `custom_gradient` /
`register_op` backward callbacks written with Snowmoon operations. Explicit
`sm.remat` regions also support
nested reverse-mode derivatives by transparently falling back to the ordinary
differentiable graph during higher-order differentiation (rematerialization is
a memory optimization). Forward-mode `jvp` propagates tangents through explicit
`remat` regions and composes with `sm.grad` in either order, including
Hessian-vector products through supported backward rules; when an outer
reverse pass tracks a primal or tangent, remat falls back to the ordinary
differentiable graph to preserve reverse-of-forward derivatives.

`vmap` returns a callable that lowers supported operations over a batch.
Use `in_axes` and `out_axes` to select one-based mapped axes, with axis 1
as the default. An input entry of `false` shares the input across examples.
If all inputs are shared, set `axis_size`. A result with `out_axes = false`
must be independent of mapped inputs. Mapped inputs must share a batch length.

Automatic batching covers elementwise/reduction/view/indexing primitives,
C2 movement/indexing composites (`roll`, `flip`, `tril`/`triu`, `repeat_interleave`,
`index_select`, `searchsorted`, `one_hot`), and spatial primitives used by
`Conv1d`/`Conv2d`/`Conv3d`, transposed convolutions, 2D/3D pooling, direct
1D/3D unfold/fold modules, and reflection/replication/circular padding
(1D/2D/3D): the mapped batch axis is flattened with each primitive's native
batch axis inside the batching rule, preserving per-example results, gradients,
JIT composition, and `out_axes` behavior. Bidirectional layers such as
`nn.bilinear` also support mapped inputs. Eager-only dynamic-shape ops such as
`masked_select` and `bincount` reject `vmap` with explicit errors; mapping
`depthwise2d` weights is likewise unsupported. Automatic batching also covers
`unsqueeze`/`squeeze` (preserving the mapped axis), recurrent zero-state
creation for `RNN`/`GRU`/`LSTM` and cell modules, fixed-capacity `nonzero`
(`nonzero_fixed`) via per-example packing, and linalg composites built from
batched primitives such as `inv`, `det`, `qr`, `svd`, `eigh`, `pinv`,
`matrix_power`, `solve`, and `solve_triangular`. Random sampling and keyed
dropout fall back to per-example execution when their mapping rule reports
that randomness is unavailable inside `vmap`, matching the corresponding
per-example draws for explicit keys, seeded generators, and keyed dropout.

```lua
local sm = require("snowmoon")
local x = sm.tensor({2, 3})
local f = sm.value_and_grad(function(t) return (t * t):sum() end)
local loss, grads = f(x)
print(loss:get(), grads[1]:get(2))
```

```text
13	6
```
