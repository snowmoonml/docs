---
title: "Sigmoid and Tanh modules"
---

```lua
sm.nn.Sigmoid()
sm.nn.sigmoid(input)
sm.sigmoid_(destination)
Tensor:sigmoid_()
sm.nn.Tanh()
sm.nn.tanh(input)
sm.nn.Softplus()
sm.nn.softplus(input)
sm.nn.LogSigmoid()
sm.nn.log_sigmoid(input)
sm.nn.Hardtanh(min_val, max_val)
sm.nn.hardtanh(input, min_val, max_val)
sm.nn.Hardswish()
sm.nn.hardswish(input)
sm.nn.Mish()
sm.nn.mish(input)
sm.nn.PReLU(options)
sm.nn.prelu(input, weight)
sm.nn.Softsign()
sm.nn.softsign(input)
sm.nn.Tanhshrink()
sm.nn.tanhshrink(input)
sm.nn.Hardsigmoid()
sm.nn.hardsigmoid(input)
sm.nn.GLU(axis)
sm.nn.glu(input, axis)
sm.nn.Threshold(threshold, value)
sm.nn.threshold(input, threshold, value)
sm.nn.Softshrink(lambd)
sm.nn.softshrink(input, lambd)
sm.nn.CELU(alpha)
sm.nn.celu(input, alpha)
sm.nn.Softmin(axis)
sm.nn.softmin(input, axis)
sm.nn.ReLU6()
sm.nn.relu6(input)
sm.nn.Hardshrink(lambd)
sm.nn.hardshrink(input, lambd)
```

Wraps the elementwise sigmoid and hyperbolic tangent functions in parameter-free modules.

## Returns

Each module preserves the input shape, dtype, and device. The functional forms
support autograd and JIT composition; `Softplus`/`LogSigmoid`/`Hardtanh`/
`Hardswish`/`Mish` and `PReLU` support FP32/BF16 inputs with FP32 gradients.
`PReLU` options are `channels` (default 1), `init` (default 0.25), `device`, and
`dtype`; its learnable weight is scalar or per-final-channel.
`Softsign`, `Tanhshrink`, `Hardsigmoid`, `GLU` (even split axis, default last),
`Threshold`, `Softshrink`, `CELU`, and `Softmin` (negative softmax) follow the
same functional/module API and FP32/BF16 fallback conventions.
