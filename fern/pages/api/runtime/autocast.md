---
title: "sm.autocast"
---

```lua
sm.autocast(dtype, fn, ...)
```

Sets the eager activation storage policy in a callback.

## Parameters

Pass a dtype string, `{ activations = dtype }`, or a table combining
`activations` and `matmul` precision scopes (for example
`{ activations = "bfloat16", matmul = "bfloat16" }`). Unknown fields and
invalid dtypes raise before the callback runs. The supported scopes are:

| Policy | Behavior |
| --- | --- |
| `"float32"` | Uses ordinary FP32 arithmetic and storage for FP32 inputs. Explicitly widen narrow inputs when you need FP32 storage. |
| `"bfloat16"` | Uses BF16 storage for eligible exact GELU and causal attention probabilities. |
| `{ activations = "bfloat16" }` | Extends BF16 storage to eligible Linear, SiLU, GELU, elementwise activation, softmax/log_softmax, convolution/transposed-convolution, normalization, pooling, and `resize2d` outputs on CUDA. |
| `"float16"` or `{ activations = "float16" }` | Extends FP16 storage to eligible FP32 CUDA outputs with FP32 internal arithmetic and FP32 gradients (the same cast-out contract as BF16 activation storage). |
| `{ matmul = "float16" }` or `{ matmul = "bfloat16", activations = ... }` | Applies `sm.matmul_precision` (FP16/BF16 CUDA matmul operands with FP32 accumulation) for the callback and optionally an activation-storage policy with nested scope restoration. |

The BF16 matmul precision paths require compute capability 8.0 or higher. The
activation policy is eager. Outputs are cast to the selected activation storage
only for eligible FP32 CUDA tensors outside capture/higher-order/forward-mode
scopes; internal activation-storage math and backward gradients remain FP32.
Use [GradScaler](/api/optim/grad-scaler) with FP16 training and keep the loss,
parameter gradients, and optimizer state in FP32.

## Returns

The callback's results. The previous policy is restored afterward.

## Eligible operations

| Activation | When it uses activation storage (BF16 or FP16) |
| --- | --- |
| GELU | `sm.nn.gelu` and `sm.nn.GELU` cast eligible FP32 CUDA outputs for both tanh and exact (`"none"`) approximations; exact GELU takes the fused path for nonempty contiguous inputs outside capture. |
| Causal attention probabilities | The fused softmax path takes nonempty, contiguous FP32 CUDA scores with square sequence axes of size 129 through 1,024, outside capture. |
| Elementwise activations | ReLU, LeakyReLU, ELU, SELU, Sigmoid, Tanh, Softplus, LogSigmoid, Hardtanh, Hardswish, Mish, Softsign, Tanhshrink, Hardsigmoid, GLU, Threshold, Softshrink, CELU, ReLU6, Hardshrink, Softmin, PReLU, SwiGLU, and LocalResponseNorm (`sm.nn` and functional/top-level wrappers) cast eligible CUDA FP32 outputs to the activation storage dtype. |
| Linear and SiLU | Eligible CUDA Linear and SiLU outputs use the activation storage dtype (Linear with bias uses the fused `linear_bias` path); matmul arithmetic remains FP32 unless a separate matmul precision is requested. |
| Convolutions | `Conv1d`/`Conv2d`/`Conv3d` and `ConvTranspose1d`/`ConvTranspose2d`/`ConvTranspose3d` cast eligible CUDA FP32 outputs after FP32 computation. |
| Normalization | `BatchNorm`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`, and `sm.nn.functional.normalize`/`Normalize` cast eligible CUDA FP32 outputs after normalization; backward gradients stay FP32. |
| Embeddings and bilinear | `Embedding`, `EmbeddingBag`, `sm.nn.functional.embedding`/`embedding_bag`, and `Bilinear` cast eligible CUDA FP32 outputs to activation storage while weights/gradients stay FP32. |
| Recurrent layers | `RNN`, `GRU`, `LSTM`, and their cells run internals in FP32 and cast outputs/states to activation storage while gradients stay FP32. |
| Softmax | `sm.nn.softmax`/`log_softmax` and `Tensor:softmax`/`log_softmax` cast eligible CUDA FP32 outputs to activation storage; backward gradients stay FP32. |
| Scaled dot-product attention | Direct `sm.nn.scaled_dot_product_attention` calls (including cached and projected `Attention` paths) cast eligible CUDA FP32 outputs to activation storage and keep internal attention arithmetic in FP32; backward gradients stay FP32. |
| Pooling | Max/average/adaptive 1D/2D/3D pooling, LP pooling, and `resize2d` cast eligible CUDA FP32 outputs to activation storage; backward gradients stay FP32. |
| Pixel layout | `pixel_shuffle`/`PixelShuffle`, `pixel_unshuffle`/`PixelUnshuffle`, and `channel_shuffle` cast eligible CUDA FP32 outputs to activation storage; backward gradients stay FP32. |

Backward gradients are FP32. To request faster arithmetic for eligible FP32 matmuls, use the separate precision scope. [Matmul precision](/api/runtime/matmul-precision)
