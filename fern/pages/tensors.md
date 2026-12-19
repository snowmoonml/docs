---
title: Tensors and gradients
description: Look up shapes, views, indexing, devices, and eager differentiation.
---

## Create and inspect tensors

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local bias = sm.tensor({10, 20, 30})
local totals = (x + bias):sum(2)
print(x:get(2, 3), totals:get(1), totals:get(2)) -- 6  66  75
```

Values are flat and row-major. Both axis numbers and indices start at **1**. Supply `{}` for a scalar shape. Tensors default to FP32 on the CPU. Use `x:shape()`, `x:dtype()`, `x:device()`, and `x:numel()` to inspect them.

| Task | API |
| --- | --- |
| Change layout | `x:reshape(shape)` for contiguous data, `x:transpose(a, b)`, `x:permute(axes)` |
| Read part of a tensor | `x:slice(axis, first, last, step)` with inclusive bounds, or `x:select(axis, index)` |
| Reduce | `x:sum(axis, keepdim)` or `x:max(axis, keepdim)` |
| Multiply matrices | `x:matmul(y)` supports vectors, matrices, and broadcastable batches |
| Move or convert | `x:to("cuda")` or `x:cast("bfloat16")` |
| Join | `sm.concat({a, b}, axis)` joins along an existing axis |
| Stack | `sm.stack({a, b})` joins equal shapes along a new first axis |

Elementwise operations broadcast from the trailing dimensions. Views share backing storage. A write such as `set_` through a view can change the original tensor. During backward, Snowmoon checks the versions of saved tensors to catch intervening writes.

Use [`clone()`](/api/tensor/clone) for independent storage and [`detach()`](/api/tensor/detach) to stop gradients while sharing storage. Use `x:detach():clone()` to do both.

## Gather and scatter

```lua
local x = sm.tensor({10, 20, 30})
local picked = x:gather(1, sm.indices({3, 1, 3}))
print(picked:get(1), picked:get(2), picked:get(3)) -- 30  10  30
```

`sm.indices` defaults to `int32` and accepts `{ dtype = "int64" }`. `gather` returns the index tensor's shape. `take_along_axis` also broadcasts over the other axes. Repeated reads add their gradient contributions. `scatter` rejects duplicate destinations, and `scatter_add` adds repeated contributions. CUDA atomic additions can vary in floating-point accumulation order.

[`argmax`](/api/tensor/argmax) returns one-based indices of the first maximum. Its output defaults to `int64`. Pass `"int32"` as the final argument for a compact index tensor when the reduction fits that type.

## Differentiate a function

Mark tensor leaves with `requires_grad = true` or `:requires_grad_()`. Backward accumulates into leaf `.grad` fields. Pass an explicit matching FP32 gradient on the result device when the output has zero or multiple elements. To reuse the same forward graph, pass `{ retain_graph = true }` as the second argument to the earlier backward call.

```lua
local x = sm.tensor({3}, {}, { requires_grad = true })
local gradient = sm.grad(function(value) return value * value end)(x)
print(gradient:get()) -- 6
```

`sm.grad` returns first-order gradients without updating `.grad`. Use `sm.no_grad(fn, ...)` for evaluation and manual parameter updates.

See [autograd behavior](/autograd-notes) for accumulated gradients,
reusing a forward pass, and errors caused by modifying saved tensors.

## Generate reproducible inputs

Pass `sm.random.generator(seed)` to `sm.rand` or `sm.randn` for a stream of draws. Save the generator with your training state. Pass `sm.random.key(seed)` for a repeatable draw and use `sm.random.fold_in(key, id)` to derive a key for each sample or step.

For operation contracts, casting rules, and extension APIs, see the [engine reference](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#tensor-api-and-local-packaging).
