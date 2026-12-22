---
title: "Regression and KL divergence losses"
---

```lua
sm.nn.mse_loss(prediction, target, options)
sm.nn.l1_loss(prediction, target, options)
sm.nn.huber_loss(prediction, target, options)
sm.nn.kl_div(log_prediction, target, options)
```

MSE and L1 calculate squared and absolute errors, respectively. Huber
uses half the squared error up to `delta`, then extends linearly. The
default `delta` is 1. Regression inputs must have matching shapes and
use FP32 or BF16. Computation returns FP32.

KL divergence measures the target distribution relative to the prediction.
Pass log probabilities for the prediction and probabilities for the target.
With `log_target = true`, pass log probabilities for both. Classes are on
the last axis by default. Use `axis` to select another axis. Zero target
mass contributes zero.

Use `reduction = "mean"` (default), `"sum"`, `"none"`, or `"parts"`.
Regression means count elements. KL means count distributions after
reducing the class axis. `"parts"` returns a loss sum and count for
[gradient accumulation](/api/optim/accumulate-gradients).
