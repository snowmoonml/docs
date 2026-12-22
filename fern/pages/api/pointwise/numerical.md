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
```

| Function | Result |
| --- | --- |
| `sigmoid` | Evaluates `1 / (1 + exp(-x))` elementwise. |
| `softplus` | Evaluates `log(1 + exp(x))` without overflow from large positive inputs. |
| `log1p`, `expm1` | Evaluate `log(1 + x)` and `exp(x) - 1` accurately near zero. |
| `logaddexp` | Adds two log-space values as `log(exp(a) + exp(b))`. Tensor operands broadcast. One operand can be a scalar. |
| `logsumexp` | Reduces `log(sum(exp(x)))` across one axis, distinct axes, or the entire tensor when axes are omitted. `keepdim = true` preserves reduced axes at size one. Empty groups and groups containing only negative infinity return negative infinity. BF16 input yields FP32. |

Suffix `_` variants write into the input and follow Snowmoon's
[mutation rules](/autograd-notes).
