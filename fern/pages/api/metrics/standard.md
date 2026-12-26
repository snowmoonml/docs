---
title: "Additional classification metrics"
---

```lua
sm.metrics.balanced_accuracy(options)
sm.metrics.mcc(options)
sm.metrics.matthews_corrcoef(options)
sm.metrics.calibration_error(options)
sm.metrics.calibration_curve(options)
sm.metrics.classwise_calibration_error(options)
sm.metrics.classification_report(options)
```

These streaming classification accumulators follow the shared `update(predictions,
targets, options)`, `compute()`, and `reset()` contract. Targets are integer
one-based class IDs; predictions are either integer class IDs matching the target
shape (requiring `num_classes`) or floating logits with one additional class axis
(`axis` selects it, default last). Updates accept a target-shaped bool/FP32
`mask` (nonzero includes) and constructor `ignore_index` excludes matching
targets. CPU and CUDA tensors are supported; tensors in an update must share a
device. Negative/bad update values fail atomically without changing accumulators.

## Balanced accuracy

`sm.metrics.balanced_accuracy(options)` computes the mean of per-class recalls
over classes that have at least one active target sample:

`balanced_accuracy = mean_c(correct_c / truth_c)`.

Options are `num_classes`, `axis`, `ignore_index`, and `adjusted` (default
`false`). With `adjusted = true`, chance is `1 / C` where `C` is the number of
classes with truth support, and the score is `(score - chance) / (1 - chance)`,
matching scikit-learn 1.5.2 `balanced_accuracy_score`. Classes absent from
targets are excluded even if predicted; empty metrics return `0`. For a single
observed class with `adjusted = true`, Snowmoon returns `0` rather than
propagating a NaN/divide-by-zero result from NumPy.

## Matthews correlation coefficient

`sm.metrics.mcc(options)` is also available as `sm.metrics.matthews_corrcoef`
and computes the binary/multiclass Matthews correlation coefficient:

`MCC = (trace(C) * s - dot(t_k, p_k)) / sqrt((s^2 - dot(p_k, p_k)) * (s^2 - dot(t_k, t_k)))`

where `C` is the confusion matrix, `t_k` are row (truth) sums, `p_k` are column
(prediction) sums, and `s` is the active sample count. Options are
`num_classes`, `axis`, and `ignore_index`. If the denominator is zero, the
result is `0` (scikit-learn 1.5.2 behavior; TorchMetrics 1.4 binary degenerate
cases return +1/-1 instead, which Snowmoon does not copy). Results lie in
`[-1, 1]`; perfect/inverse binary predictions return `1`/`-1`.

## Top-label calibration error

`sm.metrics.calibration_error(options)` computes expected calibration error
(ECE), maximum calibration error, or root-mean-square calibration error over
uniform confidence bins. Options:

| Option | Default | Behavior |
| --- | --- | --- |
| `num_classes` | Required for class-axis scores; `nil`/`2` for scalar binary | Class count. Class-axis inputs require at least 2 classes. |
| `axis` | Last | One-based class axis for class-axis predictions. |
| `ignore_index` | Unset | Target ID excluded from updates. |
| `n_bins` | `15` | Positive number of uniform `[0, 1]` confidence bins. |
| `norm` | `"l1"` | `"l1"` returns ECE `sum_i b_i |acc_i - conf_i|`; `"l2"` returns RMS calibration error `sqrt(sum_i b_i (acc_i - conf_i)^2)`; `"max"` returns largest nonempty-bin absolute gap. |
| `from_logits` | Auto (`nil`) | `nil` inspects active values: any value outside `[0, 1]` selects logits (sigmoid for scalar binary scores, softmax across classes for class-axis scores); values entirely in `[0, 1]` are treated as probabilities. `true` forces logits; `false` requires probabilities in `[0, 1]`. |
| `positive_label` | `2` | Binary scalar mode only; must be `1` or `2`. |

Two input layouts are supported:

- **Binary scalar calibration:** prediction shape equals target shape. Scores
  are probabilities/logits for the positive class; accuracy is
  `1` when the target equals `positive_label`, otherwise `0`, and confidence is
  the positive-class score. This matches TorchMetrics binary `CalibrationError`
  top-label binning (one-based target IDs `1`/`2`).
- **Multiclass top-label calibration:** prediction shape has one extra class
  axis. Confidence is the maximum class probability and accuracy is `1` only
  when the argmax class (first tie) equals the target; targets must be in
  `1..num_classes`.

Confidence bin `i` is `floor(confidence * n_bins) + 1` clamped to
`1..n_bins` (so confidence `1` enters the last bin). Empty bins contribute
nothing; empty metrics return `0`. Probabilities are not required to sum to one
when supplied directly, matching TorchMetrics 1.4 behavior. The TorchMetrics
`l2` debiasing option and per-class (classwise) calibration are not exposed.
`update` accepts `{ mask = mask }` and/or `{ sample_weight = weights }` with a
target-shaped numeric tensor of finite non-negative per-sample weights (float
or integer; `weight` is rejected). Zero-weight samples are skipped before
validation. Weights multiply balanced-accuracy and MCC class counts, calibration
bin counts/confidence sums/accuracy sums, and classwise bin sums and global
totals, so all ratios use weighted proportions. Weighted paths accumulate in
host Lua doubles; unweighted paths preserve exact integer count checks.
Negative/non-finite weights or shape/device/dtype mismatches fail atomically.
Weighted ranking and curves, classification, and confusion matrices are
documented on their pages; ranking OVO/micro, `classification_report`, and
[multilabel indicator metrics](/api/metrics/multilabel) are implemented.
Weighted text metrics remain an explicit limitation (no standard corpus
BLEU/ROUGE sample-weight definition; weighted perplexity is not bundled).

```lua
local sm = require("snowmoon")
local balanced = sm.metrics.balanced_accuracy({ num_classes = 2 })
balanced:update(sm.indices({ 1, 2, 1, 1, 1, 2 }), sm.indices({ 1, 2, 1, 1, 2, 1 }))
assert(math.abs(balanced:compute() - 0.625) < 1e-12)

local ece = sm.metrics.calibration_error({ n_bins = 2, from_logits = false })
ece:update(sm.tensor({ 0.25, 0.25, 0.55, 0.75, 0.75 }, { 5 }),
    sm.indices({ 1, 1, 2, 2, 2 }))
assert(math.abs(ece:compute() - 0.29) < 1e-6)
```

References and fixtures: NumPy references implementing scikit-learn 1.5.2
`balanced_accuracy_score` and `matthews_corrcoef`, and TorchMetrics 1.4.0
binary/multiclass `CalibrationError` double-precision binning, generated the
engine fixtures (including the documented TorchMetrics calibration examples).
## Calibration reliability curves

`sm.metrics.calibration_curve(options)` computes the binary reliability diagram
pairs of scikit-learn `calibration_curve`: `compute()` returns
`{ prob_true = {...}, prob_pred = {...} }`, where each entry is a nonempty bin's
fraction of positive targets (`prob_true`) and mean predicted probability
(`prob_pred`). Only scalar binary predictions matching the target shape are
accepted; targets are one-based class IDs `1`/`2` (`positive_label` default
`2`).

| Option | Default | Behavior |
| --- | --- | --- |
| `n_bins` | `5` | Positive number of confidence bins. |
| `strategy` | `"uniform"` | `"uniform"` uses `linspace(0, 1, n_bins + 1)`; `"quantile"` uses linearly interpolated probability percentiles (`numpy.percentile` linear method). |
| `positive_label` | `2` | Binary positive class ID, `1` or `2`. |
| `from_logits` | Auto (`nil`) | `nil` sigmoid-transforms active scores when any value is outside `[0, 1]`; `true` forces sigmoid; `false` requires probabilities in `[0, 1]`. |
| `ignore_index` | Unset | Target ID excluded from updates. |

Bin assignment uses scikit-learn's left-boundary `searchsorted` rule
(`bisect_left` over interior edges, so an exact interior edge enters the lower
bin), and empty bins are omitted. Updates accept target-shaped bool/FP32
`mask` and optional target-shaped numeric `sample_weight` (finite,
non-negative; zero-weight samples are skipped before validation). Uniform bins
and quantile edges are computed from the stored probability values in the
active positive-weight samples (unweighted `numpy.percentile` linear quantiles,
matching scikit-learn's unweighted `calibration_curve` edge rule); bin means and
counts are weighted averages using `sample_weight` (a Snowmoon extension because
scikit-learn `calibration_curve` has no `sample_weight` parameter). Input
validation is atomic. A `num_classes` option, if supplied, must be `2`.
Accumulation stores active probabilities/positives/weights (`O(samples)`) until
`reset()` so that quantile edges can be recomputed exactly. Empty metrics return
empty arrays. TorchMetrics `CalibrationError` uses uniform confidence bins and
right-boundary bucketization for ECE/MCE/RMCE; Snowmoon's calibration error
matches that metric, while this reliability curve follows scikit-learn's
`calibration_curve` including the quantile strategy and left-boundary rule.
Keras/TensorFlow does not bundle a reliability-curve API; its curve-based
metrics use fixed/bucketed thresholds instead. Calibration curve fixtures are
NumPy references implementing the inspected scikit-learn 1.5.2 algorithm and
documented example.

## Classification report

`sm.metrics.classification_report(options)` is a streaming per-class summary
built on the same weighted confusion counts as `confusion_matrix`. `update`
accepts integer class IDs or floating class-axis logits (`axis`), optional
target-shaped `mask`, and optional target-shaped numeric `sample_weight`;
zero-weight samples are skipped before class-ID validation and failed updates
leave state unchanged. `compute()` returns:

```lua
{
  accuracy = diagonal / total,
  classes = {
    { class_id = 1, precision = ..., recall = ..., f1 = ..., support = ... },
    ...
  },
  macro = { precision = ..., recall = ..., f1 = ... },
  weighted = { precision = ..., recall = ..., f1 = ... },
  micro = { precision = ..., recall = ..., f1 = ... },
}
```

`num_classes` is required and must be at least `2`; optional `labels` selects
and orders a non-empty list of unique one-based class IDs to report; optional
`zero_division` is `0`, `1`, or `"warn"` (treated as `0` without warning) and
controls zero-denominator precision/recall/F1 values. `accuracy` is the global
weighted top-1 accuracy over all classes. With the default `zero_division = 0`,
per-class denominators of zero produce `0`; `macro` averages reported classes that have a target or
prediction (matching Snowmoon's other classification metrics), `weighted`
weights per-class scores by reported target support, and `micro` sums true
positives, predicted positives, and supported targets over the reported labels.
This follows scikit-learn 1.5.2 `classification_report` /
`precision_recall_fscore_support` definitions while keeping one-based IDs,
Lua tables, finite zero-denominator results, and Snowmoon's union-support macro
convention. `reset()` clears the accumulated matrix; tests use independent
Python references in `tests/fixtures/metrics_report.lua` on CPU/CUDA.

## Classwise calibration error

`sm.metrics.classwise_calibration_error(options)` extends top-label calibration
error to classwise calibration (per-class reliability). For each class it bins
that class's predicted probability over the same uniform `[0, 1]` bins used by
`calibration_error` (right-boundary rule: bin `floor(p * n_bins) + 1`, clamped to
`1..n_bins`) and computes the weighted gap between the class probability mean
and empirical frequency of the class target; `l1` is the weighted absolute gap
(ECE), `l2` is the root weighted squared gap (RMS calibration error), and `max`
is the largest nonempty-bin absolute gap (MCE). `average = "macro"` (default)
averages all `num_classes` class errors equally; `average = "none"` returns a
one-based list of per-class errors.

Options:

| Option | Default | Behavior |
| --- | --- | --- |
| `num_classes` | Required | Class count at least `2`. |
| `axis` | Last | One-based class axis for class-axis predictions. |
| `ignore_index` | Unset | Target ID excluded from updates. |
| `n_bins` | `15` | Positive number of uniform probability bins. |
| `norm` | `"l1"` | `"l1"`, `"l2"`, or `"max"`. |
| `from_logits` | Auto | `nil` applies softmax when any active class-axis value is outside `[0, 1]`; `true` forces softmax; `false` requires probabilities in `[0, 1]` (class-axis probabilities are used directly without row-sum normalization). |
| `average` | `"macro"` | `"macro"` mean over all classes or `"none"` per-class list. |

`update(predictions, targets, options)` requires floating class-axis scores,
one-based integer targets, optional target-shaped bool/FP32 `mask` and optional
target-shaped numeric `sample_weight` (finite, non-negative; zero-weight samples
are skipped before validation), and supports CPU/CUDA tensors; ignored/masked
samples are skipped before validation. Classwise bin counts/confidence/accuracy
sums and the global total use weights when supplied. Failed
updates leave state unchanged. Empty accumulators return `0` for macro or a
zero list for `none`; `reset()` clears per-class bin sums. Each class component
is exactly the binary TorchMetrics 1.4 `CalibrationError` on the class
probability and indicator target (implemented in Snowmoon through the same
right-boundary binning); the classwise macro wrapper is a Snowmoon extension
because TorchMetrics 1.4, scikit-learn 1.5.2, NetCal confidence metrics, and
Keras expose top-label or binary reliability calibration rather than an
integrated classwise error API. Fixtures in
`tests/fixtures/metrics_classwise.lua` are NumPy references implementing this
per-class binary binning/macro average; tests cross-check each per-class value
against `sm.metrics.calibration_error` on indicator targets.

M2 metric scope is complete for this phase: curves, balanced accuracy, MCC,
top-k precision/recall, calibration error/curve/classwise calibration,
perplexity, BLEU, and ROUGE; perplexity/BLEU/ROUGE documentation lives on the
[Text metrics](/api/metrics/text) page. Deliberate limits remain documented
there (lightweight ROUGE sentence splitting rather than a full Punkt model
loader, whitespace-only BLEU tokenization variants without SacreBLEU language
tokenizers, weighted text metrics, and other M1-scope limitations documented
above).
