---
title: "Confusion matrix"
---

```lua
sm.metrics.confusion_matrix(options)
Metric:update(predictions, targets, options)
Metric:compute()
Metric:reset()
```

`sm.metrics.confusion_matrix(options)` returns a streaming accumulator for a
multiclass confusion matrix. `update` merges a batch of predictions and targets
into exact counts (or weighted floating counts when `sample_weight` is supplied);
`compute` returns the matrix as row-major nested Lua tables;
`reset` clears all counts. `update` validates the whole batch before changing
counts, so a failed update leaves the accumulator unchanged.

## Options

| Option | Default | Behavior |
| --- | --- | --- |
| `num_classes` | Required | Positive integer class count. Matrix shape is `num_classes × num_classes` unless `labels` selects a subset. |
| `labels` | All classes | Optional non-empty dense array of unique class IDs within `1..num_classes`. Output rows/columns follow the provided label order; samples whose target or prediction is outside the selected labels are ignored. |
| `axis` | Last axis | One-based class axis when `predictions` contains floating-point logits. |
| `ignore_index` | Unset | Exact integer target ID excluded from the matrix. |
| `normalize` | `"none"` | One of `"none"`, `"true"`, `"pred"`, or `"all"`. `"true"` divides each row by its target-class count, `"pred"` divides each column by its predicted-class count, and `"all"` divides by the total count. Zero denominators produce `0`. |

## Inputs and output

`targets` is an integer tensor of one-based class IDs in `1..num_classes`.
Predictions are either:

- integer IDs with the same shape as `targets`, or
- floating-point logits with one additional class axis; the axis defaults to the
  last dimension or `axis`, its width must equal `num_classes`, and the
  remaining dimensions must match `targets`. The top-1 prediction is used.

The returned matrix has rows indexed by true class `1..num_classes` and
columns indexed by predicted class `1..num_classes`, so `matrix[true][pred]` is
the count or normalized frequency. Raw counts are exact Lua integers; normalized
values are floating-point. `Metric:update` accepts `{ mask = mask }` with a
target-shaped bool or FP32 tensor where nonzero entries contribute, and
`{ sample_weight = weights }` with a target-shaped numeric (float or integer)
tensor of finite non-negative per-sample weights ([sample_weight semantics](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
and Keras `sample_weight`). Zero-weight samples are skipped before class-range
validation, matching masks and `ignore_index`; negative/non-finite weights and
shape/device/dtype mismatches fail atomically. Weighted counts are floating
point (unweighted counts remain exact integers), and normalization uses the
same row/column/total sums. CPU and CUDA batches are supported; CUDA updates copy
tensor values to the host for accumulation. Empty matrices return zeros.

The matrix orientation (`true` rows, `pred` columns), normalization modes
(`"true"` over rows, `"pred"` over columns, `"all"` over all entries), and
zero-denominator behavior match scikit-learn `confusion_matrix` and TorchMetrics
`confusion_matrix` (Keras's `metrics_utils.confusion_matrix` uses the same raw
row/column orientation). Snowmoon requires `num_classes`, uses one-based class
IDs, accepts logits directly, and returns Lua tables rather than an ndarray or
tensor. Thresholding a single scalar binary score is not included; pass binary
logits with a two-class axis or integer labels. Weighted ranking, standard/calibration, and standard classification metrics
share the same `sample_weight` option; ranking OVO/micro,
`classification_report`, and [multilabel indicator metrics](/api/metrics/multilabel)
are implemented. Weighted text metrics remain an explicit limitation.

```lua
local sm = require("snowmoon")
local metric = sm.metrics.confusion_matrix({ num_classes = 3 })
metric:update(sm.indices({ 1, 3, 2, 2 }), sm.indices({ 1, 1, 2, 3 }))
local matrix = metric:compute()
for row = 1, #matrix do print(table.concat(matrix[row], " ")) end
```

```text
1 0 1
0 1 0
0 1 0
```

Add a `normalize` option to obtain row-normalized recall or column-normalized
precision-style tables.
