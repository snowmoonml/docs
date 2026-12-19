---
title: Troubleshooting
description: Diagnose setup, tensor, training, and Notebook problems.
---

## The launcher cannot find Snowmoon or Notebook

Run `snowmoon doctor` to check the LuaJIT runtime and engine module. If the
shell cannot find the launcher, run `./install --check` from the engine
checkout and verify the install prefix is on `PATH`. If `require("snowmoon")`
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
[Tensor rules](/tensors) · [Layer and loss shapes](/nn-reference)

## Backward reports a consumed graph or a modified input

Rerun the forward after an optimizer update or in-place edit. To reuse a
forward pass, retain its graph on the earlier backward call. A write through
a view affects the same storage and can invalidate a value saved for backward.
[Autograd behavior](/autograd-notes)

## CUDA initialization fails or a model runs out of memory

Run `snowmoon doctor --require-cuda` to check initialization. If you run
out of memory during training, inspect `sm.memory.stats()`. For a new run,
try a smaller microbatch or a shorter context if live allocations are too
high. Cache trimming can return unused blocks to the driver.
[CUDA guide](/cuda) · [Microbatch guide](/batching)

## A notebook depends on the order you run cells

Use **Restart and run all** to reproduce the run from a fresh LuaJIT
session. Move setup cells above the first use of their variables. Check
that relative paths resolve from the workspace you launched.
[Notebook workspaces](/notebook-workspace)
