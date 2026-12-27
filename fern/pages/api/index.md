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
- [Linear algebra and einsum](/api/linalg)
- [Autograd](/api/autograd)
- [Devices and execution](/api/runtime)
- [Random numbers](/api/random)
- [Text generation](/api/generation)
- [Checkpoints](/api/checkpoint)
- [Indexed batching](/api/data/batches)
- [Text tokenizers](/api/data/tokenizer)
- [NumPy arrays](/api/data/npy)
- [Checkpointable streams](/api/data/stream)
- [Parallel loading and prefetch](/api/data/prefetch)
- [Native operator context](/api/extension)
- [Audio and metrics](/api/audio)
- [Classification metrics](/api/metrics)
- [Notebook Lua API](/api/notebook)
