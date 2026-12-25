---
title: "sm.nn.LogSumExp"
---

```lua
sm.nn.LogSumExp(axis)
```

Parameter-free module computing numerically stable log-sum-exp over `axis`
(default full reduction when omitted). It supports float32/bfloat16 tensors and
preserves autograd behavior of `sm.logsumexp`.
