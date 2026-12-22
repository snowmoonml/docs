---
title: "sm.matmul"
---

```lua
sm.matmul(left, right)
Tensor:matmul(right)
```

Computes a vector, matrix, or batched matrix product.

## Parameters

The two tensors must share a device. Each operand has rank at least one. The last extent of `left` must match the second-to-last extent of `right`, or the only extent if `right` is a vector. Leading batch axes broadcast.

Outside autocast, use matching floating dtypes. CPU and CUDA support matching
FP16, BF16, FP32, or FP64 inputs. CUDA autocast also allows eligible mixed
inputs. Metal uses FP32.

## Returns

An FP64 tensor for FP64 inputs and an FP32 tensor for FP32, BF16, or FP16
inputs. A left vector omits the matrix-row axis in the result. A right vector
omits the matrix-column axis. Two vectors return a scalar dot product. For
example, `{2, 1, 3, 4}` multiplied by `{1, 5, 4, 6}` produces `{2, 5, 3, 6}`.
Backward sums gradients over the batch axes expanded by broadcasting.

## Errors

Raises on mismatched inner dimensions, incompatible batch shapes, or unsupported dtypes. The [CUDA precision policy](/api/runtime/matmul-precision) controls eligible FP32 products.

## Example

```lua
local sm = require("snowmoon")
local a = sm.tensor({1, 2, 3, 4}, {2, 2})
local b = sm.tensor({2, 3})
print(a:matmul(b):get(2)) -- 18
```
