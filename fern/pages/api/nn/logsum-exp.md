---
title: "sm.nn.LogSumExp"
---

```lua
sm.nn.LogSumExp(axis)
```

Parameter-free module computing numerically stable log-sum-exp over `axis`
(default full reduction when omitted). It supports float32, float64, and
bfloat16 tensors (float64 preserves output/gradient dtype; BF16 promotes to
FP32) and preserves autograd behavior of `sm.logsumexp`.
