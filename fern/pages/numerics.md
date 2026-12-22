---
title: Numerical behavior
description: Choose dtypes, reason about shapes and views, and compare results across runs.
---

## Check the operation's dtype and axes

Tensor storage can be `float16`, `bfloat16`, `float32`, `float64`, `int32`, `int64`, or `bool`. The tensor constructor defaults to `float32`, and `sm.indices` defaults to `int64`. FP64 leaves receive FP64 gradients, while FP16 and BF16 leaves receive FP32 gradients. Axis arguments and indices are one-based. Pass `nil` for a full reduction when the operation accepts it.

| Operation | Relevant dtype and shape rule |
| --- | --- |
| [`sum`](/api/tensor/sum) and [`max`](/api/tensor/max) | Accept FP64 on CPU and CUDA. `max` requires a nonempty reduction dimension. |
| [`mean`](/api/tensor/mean) | Accepts FP32 or BF16. To reduce integer inputs, specify a floating output dtype. |
| [`argmax`](/api/tensor/argmax) | Accepts integer and floating inputs. It returns one-based indices, with `int64` output by default. Ties select the first position. |
| [`concat`](/api/tensor/concat) and [`stack`](/api/tensor/stack) | Promote mixed inputs by default. When choosing an output dtype explicitly, the default casting rule requires a safe conversion. |
| [`matmul`](/api/tensor/matmul) | Contracts the matching inner extents and broadcasts batch axes. Matching FP64 inputs produce FP64. FP16, BF16, and FP32 products produce FP32. |
| [`var`](/api/tensor/var) and [`std`](/api/tensor/std) | Default to `correction = 0`. Use `1` for sample statistics with denominator `N - 1`. |

The first call below rejects integer input. The second asks for a floating result explicitly.

```lua
local sm = require("snowmoon")
local ids = sm.indices({1, 3})
local ok = pcall(function() return ids:sum() end)
assert(not ok)
local mean = ids:mean(nil, false, "float32")
print(mean:dtype(), mean:get())
```

```text
float32	2
```

## Check aliasing and device placement

| Need | Operation | Storage behavior |
| --- | --- | --- |
| Change shape or axes | `reshape`, `permute`, `transpose`, `select`, `slice`, `expand` | View of the same storage. `reshape` requires contiguous input. Overlapping expanded views reject writes. |
| Keep values independently | `x:clone()` | Copies storage and keeps the gradient path. `x:clone({ memory_format = "contiguous" })` packs a strided input. |
| Treat values as constants for differentiation | `x:detach()` | Removes the gradient path and shares storage. Writes through an alias still change the original values. |
| Move data | `x:to(device)` | Copies to the requested device, including when it is already there. |

Elementwise broadcasting aligns axes from the right. When a gradient passes through a broadcasted operand, it sums over the axes that operand expanded. For `{3, 1} + {1, 4}`, the gradient of the result's sum has shape `{3, 1}` and value `4` at each entry of the first operand. [Tensor layout and indexing](/tensors) · [Autograd behavior](/autograd-notes)

## Compare runs at the right level

- **Random draws.** Reuse an explicit key for a repeatable draw. Save a generator's state when continuing a stream. A layer constructor with no explicit seed can use Lua's `math.random`, which is separate from a saved Snowmoon generator.
- **Training resume.** Match the build, runtime, device, settings, data order, and RNG state. A byte-for-byte result applies to the configuration and workload tested.
- **CPU and CUDA parity.** Use the same inputs and compare with tolerances appropriate to the operation and precision. Floating-point accumulation order can differ. CUDA `scatter_add` with repeated destinations can also vary between runs.
- **Training versus evaluation.** `sm.no_grad` stops gradient recording. Dropout runs when your forward function calls it. Omit the dropout call during evaluation.

[Random API](/api/random) · [Save and resume](/checkpoints) · [CUDA precision](/cuda#choose-precision) · [Benchmark and profile](/performance)
