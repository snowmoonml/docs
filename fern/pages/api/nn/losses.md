---
title: "Regression and KL divergence losses"
---

```lua
sm.nn.mse_loss(prediction, target, options)
sm.nn.l1_loss(prediction, target, options)
sm.nn.huber_loss(prediction, target, options)
sm.nn.smooth_l1_loss(prediction, target, options)
sm.nn.margin_ranking_loss(input1, input2, target, options)
sm.nn.cosine_embedding_loss(input1, input2, target, options)
sm.nn.soft_margin_loss(prediction, target, options)
sm.nn.hinge_embedding_loss(prediction, target, options)
sm.nn.nll_loss(log_probabilities, targets, options)
sm.nn.poisson_nll_loss(prediction, target, options)
sm.nn.gaussian_nll_loss(prediction, target, variance, options)
sm.nn.multilabel_soft_margin_loss(prediction, target, options)
sm.nn.triplet_margin_loss(anchor, positive, negative, options)
sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, options)
sm.nn.TripletMarginWithDistanceLoss(options)
sm.nn.binary_cross_entropy(predictions, targets, options)
sm.nn.hinge_loss(predictions, targets, options)
sm.nn.multi_margin_loss(prediction, target, options)
sm.nn.kl_div(log_prediction, target, options)
```

MSE and L1 calculate squared and absolute errors, respectively. Huber
uses half the squared error up to `delta`, then extends linearly. The
default `delta` is 1. Smooth L1 uses beta-scaled quadratic scoring below
`beta` and linear scoring above it; `beta` defaults to `1`. Margin ranking
computes `max(0, margin - target * (input1 - input2))` with matching tensor
shapes; `margin` defaults to `0`. Cosine embedding compares trailing features
against a leading-shape target of `1` or `-1` using cosine similarity, optional
`margin` (default `0`), and `epsilon` (default `1e-8`). Soft margin computes
`softplus(-prediction * target)`. Hinge embedding computes `prediction` for
target `1` and `max(0, margin - prediction)` for target `-1`; `margin` defaults
to `1`. All support matching-shape FP32, FP64, and BF16 inputs (FP64 tensors
must share dtype) and the standard reduction options. Negative log-likelihood accepts integer targets matching leading
dimensions with configurable class `axis` (default final), `ignore_index`, and
reduction; inputs are assumed to already be log probabilities. Poisson NLL
supports `log_input` (default `true`), `full` (default `false`), and positive
`eps` (default `1e-8`), requiring non-negative targets. Gaussian NLL takes a
matching `variance` tensor clamped below by `eps` (default `1e-6`), optional
`full` (default `false`) adding the Gaussian normalizing constant, and standard
reductions. Multilabel soft margin computes the class-averaged sigmoid
cross-entropy over target values, optionally selecting a class `axis` and
standard reduction. Triplet margin compares final-axis Lp distances with
`max(0, margin + d(anchor, positive) - d(anchor, negative))`, supporting
`p = 1 | 2 | math.huge`, `margin` (default `1`), positive `epsilon` (default
`1e-6`), and standard reductions. `triplet_margin_with_distance_loss` accepts
a custom `distance_function(anchor, other)` returning a tensor, positive
`margin` (default `1`), boolean `swap` (default `false`, using
`min(d(anchor,negative), d(positive,negative))`), and standard reductions; its
default distance is `sm.nn.pairwise_distance`. Multi-margin loss operates on trailing
classes with integer targets, summing `max(0, margin - x[y] + x[j])^p` over
non-target classes and dividing by the class count; `p` is `1` or `2`. Regression and margin inputs must have matching shapes and use matching
FP32, FP64, or BF16 dtype. Computation preserves FP64, returns FP32 for BF16
inputs, and BF16 keeps FP32 gradients.

KL divergence measures the target distribution relative to the prediction.
Pass log probabilities for the prediction and probabilities for the target.
With `log_target = true`, pass log probabilities for both. Classes are on
the last axis by default. Use `axis` to select another axis. Zero target
mass contributes zero.

Use `reduction = "mean"` (default), `"sum"`, `"none"`, or `"parts"`.
Regression means count elements. KL means count distributions after
reducing the class axis. `"parts"` returns a loss sum and count for
[gradient accumulation](/api/optim/accumulate-gradients).


Binary cross-entropy accepts probabilities/target values with clamped
`epsilon` (default `1e-7`), optional `weight`/`pos_weight`, and standard
reductions. Hinge loss computes `max(0, margin - target * prediction)` with
configurable non-negative `margin`.
