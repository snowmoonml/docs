---
title: "sm.nn.binary_cross_entropy"
---

```lua
sm.nn.binary_cross_entropy(predictions, targets, options)
sm.nn.BCELoss(options)
```

Computes binary cross-entropy from probabilities and matching target values.
Predictions are clamped to `[epsilon, 1 - epsilon]` (default `epsilon =
1e-7`) and negative terms use `log1p(-p)` stability. Options accept
`reduction`, non-negative `weight`, optional `pos_weight`, and positive
`epsilon`; returns FP32 loss/gradients for FP32/BF16 inputs.
