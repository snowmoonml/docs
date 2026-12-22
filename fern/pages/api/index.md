---
title: Lua API reference
---

Load the engine with `local sm = require("snowmoon")`. Within Lua Notebook cells, the kernel exposes a separate `snowmoon` global for display and widgets.

The reference describes the engine development checkout. Check [device and feature support](/support) for backend limits.

## Namespaces and objects

- [Tensor creation and methods](/api/tensor)
- [Elementwise operations](/api/pointwise)
- [Layers and losses](/api/nn)
- [Optimizers](/api/optim)
- [Autograd](/api/autograd)
- [Devices and execution](/api/runtime)
- [Random numbers](/api/random)
- [Checkpoints](/api/checkpoint)
- [Indexed batching](/api/data/batches)
- [Checkpointable streams](/api/data/stream)
- [Parallel loading and prefetch](/api/data/prefetch)
- [Native operator context](/api/extension)
- [Audio and metrics](/api/audio)
- [Classification metrics](/api/metrics)
- [Notebook Lua API](/api/notebook)
