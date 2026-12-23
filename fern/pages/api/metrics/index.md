---
title: "Classification metrics"
---

```lua
sm.metrics.accuracy(options)
sm.metrics.iou(options)
sm.metrics.precision(options)
sm.metrics.recall(options)
sm.metrics.f1(options)
Metric:update(predictions, targets, options)
Metric:compute()
Metric:reset()
```

Each constructor returns an accumulator. `update` merges a batch's counts into
the accumulator. `compute` reads the result, and `reset` clears the counts.
Scores are fractions in `[0, 1]`.

For confusion matrices, ROC AUC, and average precision, see
[Confusion matrix](/api/metrics/confusion-matrix) and
[ROC AUC and average precision](/api/metrics/ranking). For balanced accuracy,
Matthews correlation coefficient, calibration curves/error, and top-k
precision/recall, see [Additional classification metrics](/api/metrics/standard).
For perplexity and BLEU text metrics, see [Text metrics](/api/metrics/text).

## Constructor options

| Option | Behavior |
| --- | --- |
| `num_classes` | Required for IoU, precision, recall, and F1, and for accuracy with integer predictions. Accuracy otherwise infers it from the first logits batch. |
| `top_k` | Accuracy, precision, and recall only. Defaults to `1`. Higher values require logits and must not exceed the class count; IoU and F1 reject `top_k`. |
| `axis` | One-based class axis for logits. Defaults to the last axis. |
| `ignore_index` | Optional integer target ID to exclude. |
| `average` | Per-class metrics only (`iou`, `precision`, `recall`, `f1`). `"macro"` averages over classes with truth or predicted samples, `"micro"` pools counts across classes, and `"none"` returns a Lua list in class order. Absent classes have value zero in that list. Defaults to `"macro"`. |

Per-class metrics use the top-1 prediction as the predicted class unless
`top_k` is supplied for precision or recall. With `top_k = k > 1`, each sample
contributes its stable top-k class IDs as predicted positives and its single
target ID as truth: per-class `predicted` counts top-k occurrences, `matched`
counts samples where the true class is in top-k, precision is
`matched / predicted`, and recall is `matched / truth`. Macro averages include
classes that appear in targets or in the top-k predictions (absent classes with
zero denominator score zero); micro precision is
`total_matched / (samples * k)` and micro recall is the top-k accuracy
`total_matched / samples`. This matches TorchMetrics multiclass top-k one-hot
stat-score precision/recall and the micro top-k definitions documented by Keras
`Precision(top_k=...)`/`Recall(top_k=...)`, while Snowmoon keeps its existing
union-of-support macro convention. Top-k requires floating logits; integer
predictions require `top_k = 1`. For top-1, F1 is
`2 * matched / (truth + predicted)`. A class with a zero denominator has score
zero. Micro precision, recall, and F1 equal accuracy for single-label top-1
classification. Empty metrics return zero, or a list of zeros for per-class
metrics.

Pass FP32 or BF16 logits, or integer predictions the same shape as the integer
`targets`. IDs are one-based. For logits, the target shape excludes the class
axis. CPU and CUDA batches are supported. Tensors within an update must share
the same device. `update` accepts a target-shaped bool or FP32 `mask`; nonzero
entries contribute. It also accepts `{ sample_weight = weights }` with a
target-shaped numeric tensor of finite non-negative per-sample weights, matching
scikit-learn's weighted-count formulas and Keras `sample_weight` zero-weight
masking. Weights multiply each sample's contribution to accuracy, per-class
truth/predicted/matched counts, IoU, precision, recall, F1, micro/macro/none
reductions, and weighted top-k precision/recall. Zero-weight samples are skipped
before class-range validation; negative/non-finite weights or shape/device/dtype
mismatches fail atomically. Weighted paths accumulate in host Lua doubles for
CPU/CUDA correctness; the default unweighted path keeps the CPU/CUDA integer
count kernel. The update option name is `sample_weight` (`weight` is rejected).
A CUDA update reads back counts to update the Lua accumulator. Weighted ranking
metrics/curves and weighted standard/calibration metrics (`balanced_accuracy`,
`mcc`, `calibration_error`, `calibration_curve`, `classwise_calibration_error`)
use the same `sample_weight` update option; ranking also supports OVR `micro`
and Hand & Till OVO ROC AUC. `classification_report` provides weighted per-class
precision/recall/F1/support with macro/weighted/micro summaries (see
[Additional classification metrics](/api/metrics/standard)). Multilabel
indicator accuracy/precision/recall/F1/IoU with micro/macro/weighted/samples/none
averages, masks/ignore_index, and prefix-shaped `sample_weight` are documented
on the [multilabel metrics](/api/metrics/multilabel) page. Threshold-binned ROC/PR curves (`thresholds` option with bounded memory) are
documented on the ranking page. Weighted text metrics remain an explicit
limitation (corpus BLEU/ROUGE have no standard sample-weight definition and
perplexity weighting is not bundled).

```lua
local sm = require("snowmoon")
local accuracy = sm.metrics.accuracy{ top_k = 2 }
accuracy:update(sm.tensor({ 3, 2, 1 }), sm.indices({ 2 }, {}))
accuracy:update(sm.tensor({ 3, 2, 1 }), sm.indices({ 3 }, {}))
print(accuracy:compute())

local f1 = sm.metrics.f1{ num_classes = 3, average = "macro" }
f1:update(sm.indices({ 1, 2, 2, 3, 1 }), sm.indices({ 1, 1, 2, 2, 2 }))
print(f1:compute())
```

```text
0.5
0.3
```
