---
title: "Loss modules (criterions)"
---

```lua
sm.nn.CrossEntropyLoss(options)
sm.nn.MSELoss(options)
sm.nn.L1Loss(options)
sm.nn.HuberLoss(options)
sm.nn.SmoothL1Loss(options)
sm.nn.MarginRankingLoss(options)
sm.nn.CosineEmbeddingLoss(options)
sm.nn.SoftMarginLoss(options)
sm.nn.HingeEmbeddingLoss(options)
sm.nn.BCELoss(options)
sm.nn.HingeLoss(options)
sm.nn.NLLLoss(options)
sm.nn.PoissonNLLLoss(options)
sm.nn.GaussianNLLLoss(options)
sm.nn.MultiLabelSoftMarginLoss(options)
sm.nn.TripletMarginLoss(options)
sm.nn.MultiMarginLoss(options)
sm.nn.BCEWithLogitsLoss(options)
sm.nn.KLDivLoss(options)
sm.nn.CTCLoss(blank)
```

Parameter-free callable wrappers around Snowmoon's functional losses, matching
the common `criterion = nn.CrossEntropyLoss()` pattern from PyTorch and
HuggingFace training loops.

## Arguments

The constructor accepts an optional options table and validates its type.
Options are copied into the module at construction and forwarded to the
matching functional loss at each call:

- `CrossEntropyLoss` delegates to [`sm.nn.cross_entropy`](/api/nn/cross-entropy).
- `MSELoss`, `L1Loss`, `HuberLoss`, `SmoothL1Loss`, `MarginRankingLoss`, `CosineEmbeddingLoss`, `SoftMarginLoss`, and `HingeEmbeddingLoss` delegate to the corresponding regression and margin loss functions, while `NLLLoss`, `PoissonNLLLoss`, `GaussianNLLLoss`, `MultiLabelSoftMarginLoss`, `TripletMarginLoss`, and `MultiMarginLoss` delegate to their functional forms in [losses](/api/nn/losses).
- `BCEWithLogitsLoss` delegates to [`sm.nn.binary_cross_entropy_with_logits`](/api/nn/binary-cross-entropy-with-logits).
- `KLDivLoss` delegates to [`sm.nn.kl_div`](/api/nn/losses).

## Returns

A parameter-free Module with an empty `state_dict()`. Calling
`criterion(predictions, targets)` returns the loss tensor with gradients
flowing through the predictions and differentiable targets exactly as the
functional form. `train()` and `eval()` are accepted and do not change the
loss calculation.


`BCELoss` and `HingeLoss` wrap the probability binary-cross-entropy and hinge
functional losses.


`CTCLoss(blank)` wraps `sm.nn.ctc_loss` with a positive one-based blank class
ID (default `1`) and forwards `(logits, targets, lengths)` calls.
