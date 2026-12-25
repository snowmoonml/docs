---
title: "sm.logit and Tensor:logit"
---

```lua
sm.logit(input, eps)
Tensor:logit(eps)
```

Computes `log(input / (1 - input))`. Optional `eps` in `[0, 0.5]` clamps
probabilities to `[eps, 1 - eps]`; BF16 inputs promote to FP32 and round the
output back while preserving gradients.
