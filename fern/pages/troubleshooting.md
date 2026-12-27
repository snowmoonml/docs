---
title: Troubleshooting
description: Diagnose setup, tensor, training, and Notebook problems.
---

## The launcher cannot find Snowmoon or Notebook

Run `snowmoon doctor` to check the LuaJIT runtime and engine module. If the
shell cannot find the launcher, verify the install's `bin` directory is on
`PATH`. For a source build, run `make check-install` from the engine checkout.
If `require("snowmoon")`
fails in a cell, set the engine's absolute module path before launching
Notebook. [Engine installation](/engine) · [Notebook module path](/notebook#use-the-engine-in-a-cell)

## Tensor shapes, dtypes, or devices do not match

Print metadata for both operands before the failing operation. Replace
`a` and `b` with the tensors passed to that operation.

```lua
print(table.concat(a:shape(), " x "), a:dtype(), a:device())
print(table.concat(b:shape(), " x "), b:dtype(), b:device())
```

For elementwise operations, compare dimensions from the right. A pair
must match or have size one on one side. For matmul, check the contracting
dimensions. For classification, verify one-based labels and one target
per row of logits. Check the loss's target dtype.
[Tensor rules](/tensors) · [Numerical behavior](/numerics) · [Layer and loss shapes](/nn-reference)

| Error text | What to check |
| --- | --- |
| `dimension out of range` | For reductions and shape operations, count axes from 1. Use `nil` for a full reduction when the operation supports it. |
| `matmul inner dimensions must match` | Compare the last extent of the left operand with the second-to-last extent of the right operand. For a right-hand vector, use its length. |
| `sum requires float32 tensors` | Cast a BF16 operand to FP32 before the eager reduction. |
| `sum does not support integer tensors` | Cast to FP32 before summing. If you need a mean, specify a floating output dtype on `mean`. |

## Loss becomes non-finite or stops improving

1. Reproduce the failure on the CPU with one fixed batch and seed. For classification, check that the target IDs start at 1, the output has one row per target, and the loss receives raw logits.
2. Check the loss before `backward()`. Then inspect a parameter gradient before `step()`. Confirm the forward uses that parameter and that it requires gradients.
3. Once that update works, repeat it on CUDA in FP32 before enabling low-precision arithmetic. Reads such as `loss:get()` can synchronize CUDA, so remove diagnostic reads when timing the loop.

```lua
local value = loss:get()
assert(value == value and math.abs(value) < math.huge, "non-finite loss")
local gradient = assert(model.weight.grad, "missing weight gradient")
local magnitude = gradient:abs():sum():get()
assert(magnitude == magnitude and magnitude < math.huge, "non-finite weight gradient")
```

Use the gradient check after `loss:backward()` for a layer with a `weight` parameter. For held-out evaluation, use `sm.no_grad` and omit dropout in the forward. [Training loop](/training) · [Classification loss](/api/nn/cross-entropy)

## Backward reports a consumed graph or a modified input

Rerun the forward after an optimizer update or in-place edit. To reuse a
forward pass, retain its graph on the earlier backward call. A write through
a view affects the same storage and can invalidate a value saved for backward.
[Autograd behavior](/autograd-notes)

## A JIT result ignores a changed Lua value

A trace specializes on tensor inputs. Pass a changing scalar as a scalar tensor where the operation supports it. Use eager execution for changing Lua control flow, or compile a separate wrapper for each fixed configuration. A nested call to `grad` that needs higher-order differentiation raises an error. [JIT behavior](/api/runtime/jit) · [Gradient API](/api/autograd/grad)

## CUDA initialization fails or a model runs out of memory

Run `snowmoon doctor --require-cuda` to check initialization. If you run
out of memory during training, inspect `sm.memory.stats()`. For a new run,
try a smaller microbatch or a shorter context if live allocations are too
high. Cache trimming can return unused blocks to the driver.
[CUDA guide](/cuda) · [Microbatch guide](/batching) · [Profiling and memory counters](/performance#diagnose-where-memory-goes)

## A checkpoint is incompatible

Read the component names in the error. Rebuild the model and optimizer with the original parameter names, shapes, and dtypes. Match the indexed loader's options and dataset fingerprint. For the Shakespeare example, `--resume` reads the settings embedded in the checkpoint. If you passed a separate `--config` and it disagrees, regenerate the readable export from the checkpoint with `--export-settings` or resume using the embedded settings. [Save and resume training](/checkpoints)

## A notebook depends on the order you run cells

Use **Restart and run all** to reproduce the run from a fresh LuaJIT
session. Move setup cells above the first use of their variables. Check
that relative paths resolve from the workspace you launched.
[Notebook workspaces](/notebook-workspace)
