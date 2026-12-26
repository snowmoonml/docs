---
title: "ROC AUC and average precision"
---

```lua
sm.metrics.roc_auc(options)
sm.metrics.average_precision(options)
sm.metrics.roc_curve(options)
sm.metrics.precision_recall_curve(options)
sm.metrics.ndcg(options)
sm.metrics.ndcg_score(options)
sm.metrics.dcg(options)
sm.metrics.dcg_score(options)
Metric:update(scores, targets, options)
Metric:compute()
Metric:reset()
```

These constructors return streaming accumulators for threshold-independent
ranking metrics. `update` appends validated prediction-score/target pairs;
`compute` evaluates the selected metric exactly over all accumulated scores;
`reset` clears the stored scores and inferred class layout.

`sm.metrics.ndcg(options)` computes streaming Normalized Discounted Cumulative
Gain (scikit-learn `ndcg_score` semantics) over relevance targets and ranking
scores with the same shape; the final axis is the ranked item axis and leading
dimensions are query rows. Relevance targets must be finite and non-negative;
scores must be finite. Linear gains `relevance / log2(rank + 1)` are used,
ties are averaged over all permutations, rows with zero ideal gain contribute
`0`, and `options.k` optionally truncates at the top `k` items. `update` accepts
a target-shaped bool/FP32 `mask` (masked items are excluded from that row's
ranking) and `sample_weight` matching leading query dimensions (or one weight
for a 1D query). `ndcg_score` is an alias. `sm.metrics.dcg(options)` and
`dcg_score` use the same inputs/options/update rules and return the averaged
unnormalized Discounted Cumulative Gain instead of dividing by ideal DCG.

## Options

| Option | Default | Behavior |
| --- | --- | --- |
| `num_classes` | Inferred | Optional class count (at least `2`). Binary scalar scores require `2`; multiclass scores require it to match the class-axis width. |
| `average` | `"macro"` | Multiclass reduction: `"macro"`, `"weighted"` by class support, `"micro"` (OVR flattened sample-class decisions), or `"none"` returning a one-based list per class. Binary scores reject `"micro"` and ignore the other reductions. With `multi_class = "ovo"`, only `"macro"` and `"weighted"` are valid. |
| `positive_label` | `2` | Binary positive class ID, either `1` or `2` (one-based). Must not be supplied for multiclass scores. |
| `multi_class` | `"ovr"` | Scalar multiclass configuration: `"ovr"` (one-vs-rest) or `"ovo"` (Hand & Till one-vs-one ROC AUC only). `multi_class` is rejected for curves and for binary scores. `average_precision` rejects `"ovo"`. |
| `axis` | Last axis | One-based class axis for multiclass prediction scores. |
| `ignore_index` | Unset | Exact integer target ID excluded. |
| `from_logits` | Auto | Multiclass logits handling. `true` applies softmax over classes; `false` uses raw scores; `nil` applies softmax when any active score is outside `[0, 1]` (TorchMetrics-style auto-detection). Ignored for binary rank-based scoring. |
| `max_fpr` | Unset | `roc_auc` only. Standardized partial AUC over `[0, max_fpr]` for binary scores, `max_fpr` in `(0, 1]`, using McClish correction. Multiclass updates reject values other than `nil` or `1`. |
| `drop_intermediate` | `true` for `roc_curve`, `false` for `precision_recall_curve` | Exact curves only. Drops intermediate thresholds that do not change the curve shape using the scikit-learn collinearity/recall rules. Rejected by scalar ranking metrics and by explicit binned curves (`thresholds ~= nil`). |
| `thresholds` | Unset (`nil`, exact sweep) | Curves only. Positive integer `>= 2` (linear thresholds from `0` to `1` inclusive, `n` values) or a non-empty strictly increasing list of numbers in `[0, 1]`. Enables bounded-memory binned ROC/PR curves using `score >= threshold`; rejected by scalar metrics. |

`roc_curve` and `precision_recall_curve` reject both `average` and
`multi_class`; they return per-class OVR curves for multiclass inputs and a
single curve for binary inputs. `multi_class = "ovo"` is supported only by
scalar `roc_auc`, using the Hand & Till pair score
`(AUC(a_score, a_positive) + AUC(b_score, b_positive)) / 2` for each unordered
pair of target-present classes; `"macro"` averages pairs equally and
`"weighted"` weights each pair by the fraction of samples whose target lies in
either class (scikit-learn `_average_multiclass_ovo_score`). Absent classes are
skipped in Snowmoon's OVO pair set (scikit-learn instead requires every score
column to appear in `y_true`); fewer than two present classes scores `0`.
`sample_weight` and `average = "none"`/`"micro"` are rejected for OVO.
OVR `"micro"` flattens sample-class decisions in sample-major order and computes
one binary ranking metric over all decisions (repeating each sample weight for
every class), matching scikit-learn's `_average_binary_score` micro path for
ROC AUC and average precision.

`update` accepts `{ mask = mask }` with a target-shaped bool or FP32 tensor
and/or `{ sample_weight = weights }` with a target-shaped numeric tensor of
finite non-negative per-sample weights (float or integer weights are accepted;
`weight` is rejected). Nonzero mask entries and positive-weight samples
contribute; masked, ignored, and zero-weight samples are skipped before
class-ID validation, so invalid skipped labels do not fail. Weights multiply
each sample's cumulative true/false-positive contribution in binary and OVR
sweeps, supported class weights in multiclass macro/weighted reductions, and
weighted average precision/ROC AUC (including `max_fpr`). Score thresholds are
unchanged by weights; weighted curves use the same weighted cumulative counts
and scikit-learn `drop_intermediate` rules as scikit-learn's weighted
`_binary_clf_curve`. Negative/non-finite weights and shape/device/dtype
mismatches fail atomically. Weighted standard/calibration metrics and
`classification_report` are documented on the
[standard metrics](/api/metrics/standard) page, and multilabel indicator
metrics on the [multilabel metrics](/api/metrics/multilabel) page. Weighted
text metrics remain an explicit limitation rather than part of M1's
weighted/multilabel scope.

## Inputs

Targets are integer tensors of one-based class IDs. Scores are floating-point
scores or logits:

- **Binary**: `scores` has the same shape as `targets`, with any real-valued
  score (probabilities or decision values; rank-based binary metrics are
  invariant to monotonic sigmoid scaling). Targets must be class IDs `1` or `2`.
  `positive_label` selects the positive ID.
- **Multiclass one-vs-rest**: `scores` has one additional class axis whose
  width is at least `2`; `targets` matches the remaining dimensions and contains
  class IDs `1..classes`. Each class is evaluated as one-vs-rest. Probabilities
  in `[0, 1]` are used directly unless `from_logits = true`; raw logits with
  values outside `[0, 1]` are softmax-normalized automatically unless
  `from_logits = false`.

CPU and CUDA batches are supported. Metrics store per-update samples in Lua for
exact global sorting, so memory is `O(samples)` for binary and
`O(samples × classes)` for multiclass until `reset`. Empty metrics return `0`
(or a zero list when `average = "none"` and the class count is known).
Macro and weighted averages skip classes with no positive targets; `roc_auc`
also skips classes with no negative targets. With `average = "none"`, classes
without positives report `0`, and `roc_auc` also reports `0` for classes without
negatives. Two-class ROC AUC returns `0` when only one class is present;
average precision reports `0` with no positives and `1` when all targets are
positive.

## Framework semantics

Snowmoon implements exact, non-binned curves with these deliberate choices
grounded in scikit-learn, TorchMetrics, Keras/TensorFlow, and HuggingFace
Evaluate:

- **scikit-learn** computes exact `roc_auc_score` and non-interpolated step
  `average_precision_score`, supports binary, multiclass (`ovr`/`ovo`), and
  multilabel with `sample_weight`, `max_fpr`, and `average` variants including
  `micro`; binary ROC AUC raises when only one class is present. Snowmoon adopts
  the exact step AP formula, OVR/OVO multiclass reductions, OVR micro
  flattening, and standardized partial ROC AUC, but uses one-based IDs, returns
  `0` rather than raising on undefined classes, rejects OVO sample weights and
  `average = "none"`/`"micro"`, and skips absent classes in OVO pairs.
- **TorchMetrics** evaluates exact ROC/PR quantities when `thresholds = None`,
  offers optional integer/list threshold-binned confusion accumulators
  (`thresholds`), auto-applies sigmoid/softmax when predictions fall outside
  `[0, 1]`, and reduces multiclass metrics with macro, weighted, or per-class
  values; its multilabel AUROC supports a micro reduction by flattening
  labels/scores. Snowmoon follows this auto-logit convention and optional
  threshold-binned accumulators, adds OVR micro and OVO ROC AUC, while keeping
  exact default curves, using one-based labels, and supporting `positive_label`
  for binary tasks.
- **Keras/TensorFlow** uses zero-based labels and `metrics.AUC` approximates
  ROC and PR AUC using a fixed number of thresholds and Riemann summation by
  default, with `from_logits` selecting sigmoid for binary scores and a special
  interpolated PR-AUC formula. Snowmoon reports exact threshold-sweep curves and the
  scikit-learn/TorchMetrics step average precision, not Keras's bucket
  approximation or interpolated PR-AUC; `from_logits` is supported for
  multiclass scores with auto-detection when unset.
- **HuggingFace Evaluate** wraps scikit-learn `roc_auc_score` with zero-based
  labels and an explicit `multi_class = "ovr"` requirement; Snowmoon keeps the
  engine-wide one-based IDs and integrates metrics into its own streaming
  accumulators.

## ROC and precision-recall curves

`sm.metrics.roc_curve(options)` and `sm.metrics.precision_recall_curve(options)`
stream the same binary or multiclass OVR scores as `roc_auc`/`average_precision`
and compute exact non-binned threshold sweeps at `compute()` time.

- **Binary curve**: `compute()` returns
  `{ false_positive_rate = {...}, true_positive_rate = {...}, thresholds = {...} }`
  for ROC, or `{ precision = {...}, recall = {...}, thresholds = {...} }` for
  precision-recall. ROC thresholds are decreasing and start with `math.huge`
  (scikit-learn's arbitrary no-prediction threshold), with FPR/TPR starting at
  `(0, 0)`; PR precision/recall are ordered by increasing thresholds with the
  final `(precision=1, recall=0)` sentinel and no corresponding threshold.
- **Multiclass curve**: `compute()` returns a dense array (classes `1..C`) of
  those per-class binary curve tables; `axis`, `from_logits`,
  `ignore_index`, and masks match scalar ranking metrics. Multiclass curves do
  not expose `average` reductions.
- **Threshold ties** are grouped exactly as scikit-learn's
  `_binary_clf_curve`/TorchMetrics `_binary_clf_curve` (unique score values
  only). `drop_intermediate = true` uses scikit-learn's second-difference ROC
  rule or precision-recall true-positive-change rule; setting it `false` keeps
  every unique threshold.
- **Edge behavior**: empty accumulators return empty arrays. Undefined
  denominators return finite `0` (FPR/TPR/precision) rather than scikit-learn's
  NaN warnings; PR recall is `1` for all thresholds when there are no positive
  targets (matching scikit-learn/TorchMetrics). ROC uses `math.huge` for the
  initial threshold following scikit-learn, whereas TorchMetrics uses `1.0`.
- **Threshold-binned curves**: setting `thresholds` to an integer `n >= 2`
  (TorchMetrics-style `linspace(0, 1, n)`) or an explicit strictly increasing
  list in `[0, 1]` switches `roc_curve`/`precision_recall_curve` to bounded
  multi-threshold confusion-count accumulators (`O(thresholds)` memory for
  binary, `O(classes × thresholds)` for multiclass; update time
  `O(samples × thresholds)`), including sample weights and masks. Positive
  predictions at a threshold use `score >= threshold` (TorchMetrics binned
  rule), ties included. Binned ROC returns the supplied thresholds in descending
  order with one point per threshold (no `+inf`/`(0, 0)` sentinel and no
  `drop_intermediate`), while binned PR returns points in supplied-threshold
  order plus the final `(precision=1, recall=0)` sentinel and keeps thresholds
  equal to the supplied list. Undefined denominators return `0`, including
  binned PR recall when there are no positive targets (TorchMetrics binned safe
  division; exact PR uses recall `1` for that edge). Multiclass binned curves
  return the same dense per-class curve-table shape as exact OVR curves.
  Explicit `drop_intermediate` with binned thresholds is rejected. TorchMetrics
  1.4 provides integer/list/1D-tensor thresholds and vectorized/loop binned
  confusion states; Snowmoon accepts integer or strictly increasing Lua lists
  and requires increasing explicit thresholds for deterministic output.
- **Not included**: trapezoidal integration / PR-AUC variants (use exact step
  `average_precision`), Keras-style interpolated PR curves, and classwise
  averaging of curves. Exact curves are `O(samples)` or
  `O(samples × classes)` accumulators until `reset()`, while binned curves have
  the explicit memory/accuracy tradeoff above. Sample weights are supported per
  update for scalar, exact-curve, and binned-curve ranking metrics.

Ranking over multilabel indicator matrices, OVO curves, `micro`/`samples`
reductions for curves, and averaged/classwise curve reductions are not bundled
(see [multilabel indicator classification metrics](/api/metrics/multilabel) for
multilabel accuracy/precision/recall/F1/IoU).

```lua
local sm = require("snowmoon")
local scores = sm.tensor({ 0.1, 0.4, 0.35, 0.8 }, { 4 })
local targets = sm.indices({ 1, 1, 2, 2 }, { 4 })
local auc = sm.metrics.roc_auc()
auc:update(scores, targets)
local ap = sm.metrics.average_precision()
ap:update(scores, targets)
local roc = sm.metrics.roc_curve({ positive_label = 2 })
roc:update(scores, targets)
local curve = roc:compute()
assert(curve.thresholds[1] == math.huge)
assert(#curve.false_positive_rate == #curve.thresholds)
print(("%.3f %.3f"):format(auc:compute(), ap:compute()))
```

```text
0.750 0.833
```
