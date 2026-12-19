---
title: Lua API reference
---

Load the engine with `local sm = require("snowmoon")`. Within Lua Notebook cells, the kernel exposes a separate `snowmoon` global for display and widgets.

The reference describes the engine development checkout, including `sm.nn.log_softmax` and integer class IDs.

## Namespaces and objects

- [Tensor creation and methods](/api/tensor)
- [Elementwise operations](/api/pointwise)
- [Layers and losses](/api/nn)
- [Optimizers](/api/optim)
- [Autograd](/api/autograd)
- [CUDA and execution](/api/runtime)
- [Random numbers](/api/random)
- [Checkpoints](/api/checkpoint)
- [Native operator context](/api/extension)
- [Audio and metrics](/api/audio)
- [Notebook Lua API](/api/notebook)
