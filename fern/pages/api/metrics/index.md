---
title: "Classification metrics"
---

```lua
sm.metrics.accuracy(options)
sm.metrics.iou(options)
sm.metrics.precision(options)
sm.metrics.recall(options)
sm.metrics.f1(options)
sm.metrics.accuracy_score(options)
sm.metrics.categorical_accuracy(options)
sm.metrics.sparse_categorical_accuracy(options)
sm.metrics.precision_score(options)
sm.metrics.recall_score(options)
sm.metrics.f1_score(options)
sm.metrics.iou_score(options)
sm.metrics.balanced_accuracy_score(options)
sm.metrics.roc_auc_score(options)
sm.metrics.average_precision_score(options)
sm.metrics.top_k_accuracy(options)
sm.metrics.top_k_accuracy_score(options)
sm.metrics.top_k_categorical_accuracy(options)
sm.metrics.sparse_top_k_categorical_accuracy(options)
sm.metrics.sensitivity(options)
sm.metrics.matthews_corrcoef_score(options)
sm.metrics.calibration_error_score(options)
sm.metrics.specificity(options)
sm.metrics.specificity_score(options)
sm.metrics.negative_predictive_value(options)
sm.metrics.npv(options)
sm.metrics.false_positive_rate(options)
sm.metrics.fpr(options)
sm.metrics.tpr(options)
sm.metrics.false_negative_rate(options)
sm.metrics.fnr(options)
sm.metrics.ppv(options)
sm.metrics.positive_predictive_value(options)
sm.metrics.tnr(options)
sm.metrics.true_negative_rate(options)
sm.metrics.true_positive_rate(options)
sm.metrics.true_positive_rate_score(options)
sm.metrics.true_negative_rate_score(options)
sm.metrics.sensitivity_score(options)
sm.metrics.false_positive_rate_score(options)
sm.metrics.false_negative_rate_score(options)
sm.metrics.negative_predictive_value_score(options)
sm.metrics.fbeta(options)
sm.metrics.fbeta_score(options)
sm.metrics.false_discovery_rate(options)
sm.metrics.fdr(options)
sm.metrics.fdr_score(options)
sm.metrics.false_omission_rate(options)
sm.metrics.fom(options)
Metric:update(predictions, targets, options)
Metric:compute()
Metric:reset()
sm.metrics.cohen_kappa(options)
sm.metrics.cohen_kappa_score(options)
sm.metrics.brier_score(options)
sm.metrics.brier_score_loss(options)
sm.metrics.log_loss(options)
sm.metrics.log_loss_score(options)
sm.metrics.mean_absolute_error(options)
sm.metrics.mae(options)
sm.metrics.mean_squared_error(options)
sm.metrics.mse(options)
sm.metrics.root_mean_squared_error(options)
sm.metrics.rmse(options)
sm.metrics.r2_score(options)
sm.metrics.r2(options)
sm.metrics.mean_absolute_percentage_error(options)
sm.metrics.mape(options)
sm.metrics.explained_variance_score(options)
sm.metrics.evs(options)
sm.metrics.median_absolute_error(options)
sm.metrics.medae(options)
sm.metrics.mean_squared_log_error(options)
sm.metrics.msle(options)
sm.metrics.root_mean_squared_log_error(options)
sm.metrics.rmsle(options)
sm.metrics.max_error(options)
sm.metrics.maxerr(options)
sm.metrics.hamming(options)
sm.metrics.hamming_loss(options)
sm.metrics.hamming_error(options)
sm.metrics.error_rate(options)
sm.metrics.misclassification_rate(options)
sm.metrics.zero_one_loss(options)
sm.metrics.multilabel_hamming(options)
sm.metrics.multilabel_fbeta(options)
sm.metrics.multilabel_subset_accuracy(options)
sm.metrics.multilabel_confusion_matrix(options)
sm.metrics.dice(options)
sm.metrics.dice_score(options)
sm.metrics.dice_coefficient(options)
sm.metrics.jaccard(options)
sm.metrics.jaccard_score(options)
sm.metrics.jaccard_index(options)
sm.metrics.precision_recall_fscore_support(options)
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


Scikit-style aliases `accuracy_score`, `precision_score`, `recall_score`,
`f1_score`, `iou_score`, `balanced_accuracy_score`, `roc_auc_score`, and
`average_precision_score` forward to the corresponding metric constructors.
Keras-style `categorical_accuracy` and `sparse_categorical_accuracy` alias
classification `accuracy`, while `hamming` aliases the `hamming_loss`
dispatcher (classification or multilabel based on `num_labels`).


`sm.metrics.top_k_accuracy(options)` requires a `top_k` option and forwards to
`accuracy` with that top-k configuration.


`sm.metrics.top_k_accuracy_score` is an alias of `top_k_accuracy`.
`top_k_categorical_accuracy` and `sparse_top_k_categorical_accuracy` are Keras-
style aliases with the same explicit `top_k` requirement and logits/target
behavior.


`sm.metrics.sensitivity` is an alias for `recall`.


`matthews_corrcoef_score` and `calibration_error_score` alias
`matthews_corrcoef` and `calibration_error`.


`specificity`, `negative_predictive_value`, and `false_positive_rate` are
per-class classification metrics supporting macro/micro/none averaging and
standard options. Aliases: `specificity_score`, `npv`, `fpr`, and `tpr`
(alias for recall).


`false_negative_rate` is FN/(FN+TP) per class with macro/micro/none averaging.
Aliases: `fnr`, `ppv`/`positive_predictive_value` (precision), and
`tnr`/`true_negative_rate` (specificity).


`fbeta` supports positive `beta` and macro/micro/none averaging;
`false_discovery_rate` is FP/(FP+TP) and `false_omission_rate` is
FN/(FN+TN). Aliases: `fbeta_score`, `fdr`, `fdr_score`, and `fom`.


`cohen_kappa(options)` is a streaming Cohen's kappa agreement metric backed by
the confusion matrix; options accept `num_classes` (required), `axis`,
`ignore_index`, and `weights` (`"none"`, `"linear"`, or `"quadratic"`), and
updates accept the same prediction/target forms as `confusion_matrix`.
`cohen_kappa_score` is an alias.


`brier_score(options)` and `log_loss(options)` are streaming probabilistic
metrics requiring `num_classes`; options support `axis`, `ignore_index`,
`from_logits`, and `epsilon` (log loss, default `1e-15`). Updates accept
floating probabilities/logits with a class axis and integer targets, plus
`mask` and `sample_weight`. Brier averages squared error over active samples
and classes; log loss averages negative log-probability of the target class.
`brier_score_loss` and `log_loss_score` are aliases.


Regression metrics are streaming accumulators over numeric prediction/target
tensors of matching shape and device, with update-level `mask` and
`sample_weight` support. `mean_absolute_error` (`mae`),
`mean_squared_error` (`mse`), `root_mean_squared_error` (`rmse`), `r2_score`
(`r2`), and `mean_absolute_percentage_error` (`mape`) return zero for empty
selections and reject non-finite values; MAPE requires nonzero targets.


Additional streaming regression metrics: `explained_variance_score` (`evs`),
`median_absolute_error` (`medae`, weighted median of absolute errors),
`mean_squared_log_error` (`msle`, requiring predictions/targets `> -1`),
`root_mean_squared_log_error` (`rmsle`), and `max_error` (`maxerr`).


Single-label classification error metrics: `hamming_loss`, `hamming_error`,
`error_rate`, `misclassification_rate`, and `zero_one_loss` are aliases for
`1 - accuracy` with the same num_classes/axis/ignore_index/top_k, mask, and
sample-weight behavior as `accuracy`.


`hamming_loss` (and its `hamming_error`, `error_rate`,
`misclassification_rate`, `zero_one_loss` aliases) dispatches to single-label
classification error when `num_classes` is provided, or to multi-label
indicator/probability Hamming loss when `num_labels` is provided
(`average` defaults to `micro` in the multi-label case).
`multilabel_hamming` is an explicit multi-label alias.


`dice`, `dice_score`, and `dice_coefficient` alias `f1`; `jaccard`,
`jaccard_score`, and `jaccard_index` alias `iou`.


`precision_recall_fscore_support(options)` returns a streaming classifier
metric whose `compute()` returns `precision, recall, f1, support` arrays for
`average = "none"` (default) or scalar precision/recall/f1 for `"micro"`,
`"macro"`, or `"weighted"`. It supports `num_classes`, `axis`, `ignore_index`,
`labels`, masks, sample weights, logits, and integer predictions.
