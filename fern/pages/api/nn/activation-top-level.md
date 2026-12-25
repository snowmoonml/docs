---
title: "Top-level activation functions and Tensor methods"
---

```lua
sm.relu(input)
Tensor:relu()
sm.leaky_relu(input, negative_slope)
Tensor:leaky_relu(negative_slope)
sm.elu(input, alpha)
Tensor:elu(alpha)
sm.selu(input)
Tensor:selu()
sm.gelu(input, options)
Tensor:gelu(options)
sm.silu(input)
Tensor:silu()
sm.swish(input)
Tensor:swish()
sm.mish(input)
Tensor:mish()
sm.hardswish(input)
Tensor:hardswish()
sm.softsign(input)
Tensor:softsign()
sm.hardsigmoid(input)
Tensor:hardsigmoid()
sm.hardtanh(input, min_val, max_val)
Tensor:hardtanh(min_val, max_val)
sm.tanhshrink(input)
Tensor:tanhshrink()
sm.log_sigmoid(input)
Tensor:log_sigmoid()
sm.threshold(input, threshold, value)
Tensor:threshold(threshold, value)
sm.softshrink(input, lambd)
Tensor:softshrink(lambd)
sm.hardshrink(input, lambd)
Tensor:hardshrink(lambd)
sm.relu6(input)
Tensor:relu6()
sm.celu(input, alpha)
Tensor:celu(alpha)
sm.softmin(input, axis)
Tensor:softmin(axis)
sm.softmax(input, axis)
Tensor:softmax(axis)
sm.log_softmax(input, axis)
Tensor:log_softmax(axis)
sm.glu(input, axis)
Tensor:glu(axis)
sm.swiglu(gate, up)
Tensor:swiglu(up)
sm.prelu(input, weight)
Tensor:prelu(weight)
```

These top-level helpers forward to the same activation implementations as
`sm.nn.*` and have matching Tensor methods. They preserve shape/device and
support autograd, JIT composition, and BF16 promotion/rounding where the
underlying activation supports it.


Additional activation exports: `hardsigmoid`, `hardtanh`, `tanhshrink`,
`log_sigmoid`, `threshold`, `softshrink`, `hardshrink`, `relu6`, `celu`, and
`softmin`, each with matching Tensor methods.


Additional top-level exports: `softmax`, `log_softmax`, `glu`, `swiglu`, and
`prelu` with matching Tensor methods. `softmax`/`log_softmax` support BF16
promotion and rounding.
