---
title: "Sigmoid, softplus, and stable logarithms"
---

```lua
sm.sigmoid(input)
Tensor:sigmoid()
sm.sigmoid_(input)
Tensor:sigmoid_()
sm.softplus(input)
Tensor:softplus()
sm.softplus_(input)
Tensor:softplus_()
sm.log1p(input)
Tensor:log1p()
sm.log1p_(input)
Tensor:log1p_()
sm.expm1(input)
Tensor:expm1()
sm.expm1_(input)
Tensor:expm1_()
sm.logaddexp(left, right)
Tensor:logaddexp(right)
sm.logsumexp(input, axes, keepdim)
Tensor:logsumexp(axes, keepdim)
sm.clamp(input, minimum, maximum)
Tensor:clamp(minimum, maximum)
sm.clip(input, minimum, maximum)
Tensor:clip(minimum, maximum)
sm.square(input)
Tensor:square()
sm.rsqrt(input)
Tensor:rsqrt()
```

| Function | Result |
| --- | --- |
| `sigmoid` | Evaluates `1 / (1 + exp(-x))` elementwise. |
| `softplus` | Evaluates `log(1 + exp(x))` without overflow from large positive inputs. |
| `log1p`, `expm1` | Evaluate `log(1 + x)` and `exp(x) - 1` accurately near zero. |
| `logaddexp` | Adds two log-space values as `log(exp(a) + exp(b))`. Tensor operands broadcast. One operand can be a scalar. |
| `logsumexp` | Reduces `log(sum(exp(x)))` across one axis, distinct axes, or the entire tensor when axes are omitted. `keepdim = true` preserves reduced axes at size one. Empty groups and groups containing only negative infinity return negative infinity. BF16 input yields FP32. |
| `clamp`, `clip` | Limits values to an optional lower and upper bound. Omit one bound by passing `nil`; at least one bound is required. Bounds are numbers or broadcastable tensors. Numeric bounds must satisfy `minimum <= maximum`, and a NaN bound is rejected. NaNs in the input propagate. With numeric bounds, values at or beyond a bound saturate to that bound and receive zero input gradient at the exact boundary; tensor bounds use maximum/minimum semantics and split gradients on ties. `clip` is an alias of `clamp`. |
| `square` | Multiplies the input by itself elementwise and differentiates normally. |
| `rsqrt` | Computes `1 / sqrt(x)` elementwise with gradients through both square root and division. Zero yields infinity and negative inputs yield NaN. |

Suffix `_` variants write into the input and follow Snowmoon's
[mutation rules](/autograd-notes).
