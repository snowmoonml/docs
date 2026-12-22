---
title: "Comparison with PyTorch and JAX"
---

Snowmoon matches the common eager training surface used by PyTorch and JAX
programs: dense tensors and views, broadcasting, reverse-mode autograd and
selected higher-order/forward-mode transforms, `vmap`, custom gradients and
operators, `Module` state management, convolution/pooling/normalization,
recurrent cells, causal and bidirectional attention, losses, optimizers with
parameter groups and schedules, gradient clipping/accumulation, mixed
precision, checkpointing, DLPack, ONNX export, and JIT replay.

`tests/models.lua` in the engine checkout exercises simple through composite
training loops on CPU: linear regression, an MLP classifier, a CNN with
BatchNorm, an MLP autoencoder, a VAE, LSTM and GRU sequence classifiers, a
non-causal Transformer encoder, and a GAN with alternating updates. Existing
reference tests also compare numerical gradients and model forward/backward
results with LibTorch where available.

## Porting conventions

- Indices, axes, and class labels are one-based. Image and sequence tensors
  are channels/last-axis oriented (`{batch, height, width, channels}` and
  `{batch, time, features}`), while convolution weights keep output-first
  shapes and recurrent cell weights match PyTorch's gate layout.
- Devices are selected at construction time (`{ device = "cuda" }`) rather
  than by mutating a module afterward. Random draws require an explicit
  `sm.random.generator` or immutable key; use `fold_in` for reproducible
  logical subkeys.
- Optimizers use Snowmoon's documented defaults; save named state with
  `sm.checkpoint` and validate tensor names, shapes, and dtypes on load.
- `sm.jit` is a replay compiler over eager operations, not a Python-level
  source translator. Keep Lua control flow driven by shapes or static values
  and use `sm.where` for tensor-driven choices.
- One-based `nn.Flatten` defaults to the batch-preserving `start_axis = 2`;
  pass explicit one-based bounds for other layouts. `sm.nn.Attention` defaults
  to causal masking; pass `causal = false` for bidirectional encoder attention.

## Deliberate gaps

The following areas are scope choices or follow-up work rather than silent
failures:

- No general linear-algebra decompositions (`svd`, `qr`, `eigh`, `inv`,
  `solve`) or complex/einsum notation.
- No high-level Transformer encoder/decoder containers; compose
  `Attention` or `scaled_dot_product_attention` with `Sequential`/`Module`.
- Recurrent layers are single-layer and unidirectional; stack modules for
  depth or bidirectionality.
- Modules do not expose an in-place `to(device)` migration.
- Optimizers cover SGD, AdamW, RMSprop, and Adagrad, not coupled Adam,
  LBFGS, or Adamax.
- Classification metrics cover accuracy/top-k and IoU plus audio word error
  rate/CTC metrics rather than a broad metric library.
- Distributed execution targets data-parallel/sharded single-host training
  rather than multi-node tensor/pipeline parallelism.

The convenience APIs added alongside this comparison — comparisons,
`clamp`/`clip`/`square`/`rsqrt`, shape views, like constructors, `linspace`,
`item`, activation functions/modules, `Sequential`, `Flatten`, `Identity`,
and non-causal `Attention` — are covered by the engine tests and API
reference pages.
