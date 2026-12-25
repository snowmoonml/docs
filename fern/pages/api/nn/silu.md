---
title: "sm.nn.silu"
---

```lua
sm.nn.silu(input)
sm.nn.swiglu(gate, up)
sm.nn.SwiGLU()
sm.nn.SiLU()
sm.nn.swish(input)
sm.nn.Swish()
```

Applies the sigmoid linear unit, `x * sigmoid(x)`, elementwise. SiLU is also called Swish with a coefficient of one. `sm.nn.SiLU()` wraps it in a parameter-free module.

Accepts an FP32 or BF16 tensor on CPU or CUDA. The result has the input shape, dtype, and device. BF16 inputs use wider arithmetic and round at the output. The backward rule returns an FP32 gradient and preserves representable values for large negative inputs.

Use SiLU on the gate projection of a SwiGLU block, then multiply it by the value projection. The same function also works on individual activations without a gate.

```lua
local sm = require("snowmoon")
local gate = sm.tensor({-1, 0, 1})
local up = sm.tensor({2, 2, 2})
local activated = sm.nn.silu(gate) * up
print(string.format("%.3f %.3f %.3f", activated:get(1), activated:get(2), activated:get(3)))
```

```text
-0.538 0.000 1.462
```

## `sm.nn.swiglu(gate, up)`

Computes the SwiGLU activation, `silu(gate) * up`, for matching tensor shapes and
devices. On contiguous eager float32 CPU or CUDA inputs (and CUDA BF16 inputs under
explicit `sm.autocast({ activations = "bfloat16" })` storage) it uses a fused
forward/backward path that computes both gate and up gradients with FP32
gradients; other devices, dtypes, layouts, transforms, and capture/replay fall
back to the composition `sm.nn.silu(gate) * up`.


## `sm.nn.SwiGLU()`

Callable two-input module returning `sm.nn.swiglu(gate, up)`. It accepts
matching gate/up tensors and preserves autograd, dtype, and device behavior of
the functional helper.


`sm.nn.swish` is an alias for `sm.nn.silu`; `sm.nn.Swish()` returns the same
parameter-free module as `sm.nn.SiLU()`.
