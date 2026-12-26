---
title: "Multilabel indicator metrics"
---

```lua
sm.metrics.multilabel_accuracy(options)
sm.metrics.multilabel_precision(options)
sm.metrics.multilabel_recall(options)
sm.metrics.multilabel_f1(options)
sm.metrics.multilabel_iou(options)
sm.metrics.multilabel_fbeta(options)
sm.metrics.multilabel_subset_accuracy(options)
sm.metrics.multilabel_confusion_matrix(options)
Metric:update(predictions, targets, options)
Metric:compute()
Metric:reset()
```

These streaming accumulators evaluate multilabel binary label indicators with a
trailing label axis (`[..., num_labels]`, batch-first/channels-last convention).
Targets are integer or boolean indicator tensors containing only `0`/`1`;
predictions are either integer/boolean indicators of the same shape (values
`0`/`1`) or floating-point scores of the same shape. Floating predictions are
thresholded with the strict rule `score > threshold` (default `threshold = 0.5`,
matching TorchMetrics/Keras `> threshold`): with `from_logits = true` they pass
through elementwise sigmoid first; with `false` they must already lie in
`[0, 1]`; with `nil` (default) sigmoid is applied automatically when any active
score lies outside `[0, 1]` (TorchMetrics-style auto-logit detection).
`from_logits` is rejected for integer/boolean predictions.

`multilabel_fbeta(options)` adds beta-weighted F-beta (`beta = 1` default,
positive finite) per-label/micro/macro/weighted/samples/none scoring.
`multilabel_confusion_matrix(options)` returns a dense `{num_selected_labels,
2, 2}` array (or `{samples, 2, 2}` with `samplewise = true`) of
`{{tn, fp}, {fn, tp}}` counts per selected label/sample, matching
scikit-learn `multilabel_confusion_matrix` semantics; optional `labels` selects
and orders one-based label IDs, and `threshold`/`from_logits`/`ignore_index`/
update `mask` and prefix `sample_weight` follow the other multilabel metrics.
`multilabel_subset_accuracy(options)` computes exact per-sample set match
(fraction of active samples where every label prediction equals its target,
with optional `threshold`, `from_logits`, `ignore_index`, update `mask`, and
prefix-shaped `sample_weight`; empty samples are skipped). All multilabel
metrics accept `zero_division` (`0`, `1`, or `"warn"` treated as `0`) for
zero-denominator precision/recall/F1/F-beta/IoU values, matching scikit-learn
zero-division conventions while retaining Snowmoon's finite empty-metric
results.

## Options

| Option | Default | Behavior |
| --- | --- | --- |
| `num_labels` | Required | Positive integer equal to the trailing label-axis width. |
| `threshold` | `0.5` | Strict positive threshold in `[0, 1]` for floating predictions. |
| `from_logits` | Auto (`nil`) | `nil` auto-detects logits outside `[0, 1]`, `true` forces sigmoid, `false` requires probabilities in `[0, 1]`. Rejected for indicator predictions. |
| `average` | `"macro"` | `"micro"`, `"macro"`, `"weighted"`, `"samples"`, or `"none"` (per-label one-based list). `multilabel_accuracy` supports micro/macro/weighted/none only. |
| `ignore_index` | Unset | Exact integer target element value excluded before `0`/`1` validation. |
| `labels` | All labels | Confusion matrix only: non-empty dense unique one-based label IDs selecting and ordering output matrices. |
| `samplewise` | `false` | Confusion matrix only: return one `2 x 2` matrix per prefix sample instead of one per label. |

`update(predictions, targets, options)` accepts optional target-shaped bool or
FP32 `mask` (nonzero includes) and optional **prefix-shaped** numeric
`sample_weight` matching the target shape without its trailing label axis (for
example shape `[N]` for a `[N, num_labels]` target, generalizing scikit-learn's
per-sample `sample_weight`). Sample weights must be finite and non-negative;
zero-weight samples are skipped before target/prediction validation. Masked,
ignored, and zero-weight elements are skipped before validation; invalid active
targets, invalid active indicator predictions, non-finite score values, or
invalid weights fail atomically without changing accumulated state. Prefix
dimensions are flattened in row-major order into samples; tensors in an update
must share a device (CPU/CUDA). `reset()` clears all counts.

## Metric definitions

For each label `c` and active element, counts accumulate weighted by the
sample weight: `tp` (target `1`, predicted `1`), `fp` (`0`, `1`), `fn` (`1`,
`0`), and `tn` (`0`, `0`). Zero denominators produce finite `0`:

- `multilabel_precision`: `tp / (tp + fp)`
- `multilabel_recall`: `tp / (tp + fn)`
- `multilabel_f1`: `2 * tp / (2 * tp + fp + fn)`
- `multilabel_iou`: `tp / (tp + fp + fn)`
- `multilabel_accuracy`: elementwise `(tp + tn) / (tp + tn + fp + fn)`

Reductions:

- **`micro`**: sum `tp/fp/tn/fn` over all labels and apply the metric formula.
- **`macro`**: unweighted mean over all `num_labels` per-label scores (all-zero
  labels contribute `0` for precision/recall/F1/IoU, matching TorchMetrics).
- **`weighted`**: per-label scores weighted by support `tp + fn`; returns `0`
  when total support is zero.
- **`none`**: dense list of per-label scores in label order.
- **`samples`** (except accuracy): compute each sample's precision/recall/F1/IoU
  over its active labels (unweighted counts within the sample), then average
  sample scores weighted by that sample's `sample_weight` (default `1`); samples
  with no active labels are skipped and an empty accumulator returns `0`.

Empty accumulators return `0`, or a zero list for `average = "none"`.
`sample_weight` is not applied inside per-sample counts; it weights the final
sample average, and macro/weighted counts scale by weights when `average` is
micro/macro/weighted/none.

## Framework semantics and limits

- **TorchMetrics 1.4** multilabel stat scores use elementwise `tp/fp/tn/fn`,
  auto sigmoid when any prediction is outside `[0, 1]`, strict `> threshold`,
  and micro/macro/weighted/none reductions. Snowmoon follows those definitions
  and formulas with channels-last tensors and Lua tables.
- **scikit-learn 1.5.2** `precision_recall_fscore_support`, `jaccard_score`,
  `multilabel_confusion_matrix`, and `sample_weight` use indicator labels with
  micro/macro/weighted/samples/none; Snowmoon follows its per-label and
  `samples` averaging formulas and per-sample weight concept while using
  one-based label positions, finite zero denominators, and no sparse matrices.
  scikit-learn `accuracy_score` in the multilabel case is *subset* (exact
  match) accuracy; Snowmoon's `multilabel_accuracy` intentionally follows
  TorchMetrics/Keras elementwise accuracy instead (use `macro`/`none` for
  per-label accuracy or a report helper if subset accuracy is required later).
- **Keras 3.6** binary/accuracy metrics use elementwise comparison and strict
  `> threshold` with explicit sigmoid handling; Snowmoon adds auto-logit
  detection and per-label reductions.
- `sm.metrics.multilabel_confusion_matrix` follows scikit-learn 1.9.1
  `multilabel_confusion_matrix` values/ordering for full labels, selected
  `labels`, `samplewise`, and sample weights; `update`/`compute`/`reset` stay
  streaming and validate atomically.
- Not included: sparse indicators, threshold-curve/AUC variants for multilabel indicators,
  per-output-dimension samplewise reduction (`multidim_average = "samplewise"`
  in TorchMetrics), and raw TP/FP/TN/FN stat-score output outside the confusion
  matrix helper. Fixtures in
  `tests/fixtures/metrics_multilabel.lua` are independent Python references
  implementing TorchMetrics 1.4 stat-score formulas plus scikit-learn 1.5.2
  samples averaging; tests in `tests/metrics/multilabel_test.lua` cover
  CPU/CUDA, logits/thresholds, bool/int/float inputs, masks, ignore_index,
  prefix-shaped weights, streaming, reset, rollback, and validation.
