---
title: "sm.autocast"
---

```lua
sm.autocast(dtype, fn, ...)
```

Sets the eager activation storage policy in a callback.

## Parameters

Pass a dtype string or `{ activations = dtype }`. The supported scopes are:

| Policy | Behavior |
| --- | --- |
| `"float32"` | Uses ordinary FP32 arithmetic and storage for FP32 inputs. Explicitly widen narrow inputs when you need FP32 storage. |
| `"bfloat16"` | Uses BF16 storage for eligible exact GELU and causal attention probabilities. |
| `{ activations = "bfloat16" }` | Extends BF16 storage to eligible Linear and SiLU outputs. |
| `"float16"` or `{ activations = "float16" }` | Uses FP16 CUDA matmul operands with FP32 accumulation. Eligible Linear outputs use FP16 storage. |

The CUDA BF16 paths require compute capability 8.0 or higher. The activation
policy is eager. Use [GradScaler](/api/optim/grad-scaler) with FP16 training
and keep the loss, parameter gradients, and optimizer state in FP32.

## Returns

The callback's results. The previous policy is restored afterward.

## Eligible operations

| Activation | When it uses BF16 storage |
| --- | --- |
| Exact GELU | `sm.nn.gelu(input, "none")` takes the fused path for a nonempty, contiguous FP32 CUDA input outside capture. |
| Causal attention probabilities | The fused softmax path takes nonempty, contiguous FP32 CUDA scores with square sequence axes of size 129 through 1,024, outside capture. |

The default tanh approximation of GELU uses its ordinary output dtype. Backward gradients are FP32. To request faster arithmetic for eligible FP32 matmuls, use the separate precision scope. [Matmul precision](/api/runtime/matmul-precision)
