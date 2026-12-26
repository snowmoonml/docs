---
title: "sm.eval"
---

```lua
sm.eval.task(spec, options)
sm.eval.decontaminate(evaluation, corpus, options)
sm.eval.normalize_text(text)
sm.eval.word_ngrams(text, ngram_size)
sm.eval.evaluate(task, options)
sm.eval.diagnose(options)
sm.eval.compare(reference, candidate, options)
sm.eval.report_json(report)
sm.eval.report_decode(source)
```

`sm.eval` is a small, host-side evaluation harness for deterministic
conditional/cloze and multiple-choice scoring, free-form generation scoring,
dataset hygiene checks, and evaluation-quality criteria. It composes existing
Snowmoon metrics (`accuracy`, `log_loss`, `exact_match`) and generation rather
than implementing a separate metric stack. It does not load remote datasets,
run a judge model, or claim full LightEval/OLMES parity.

## Tasks, held-out splits, and decontamination

```lua
sm.eval.task({
  name = "toy_cf",
  formulation = "cf",              -- "cf", "mcf", "probability", or "fg"
  model_phase = "base",            -- "base" or "post_training"
  long_context = "ruler_style",    -- optional: "ruler_style" or "after_sft"
  exact_match_lowercase = false,   -- optional, default false
  splits = {
    train = { ... },               -- optional
    validation = { ... },          -- required unless test is present
    test = { ... },                -- final held-out split
  },
}, {
  decontamination_ngram_size = 8,  -- default 8
  reject_contamination = true,     -- default true
  decontamination_corpus = { ... }, -- optional extra strings or prompt items
})
```

Task specification fields are strictly validated. Items require a nonempty
string `id`, a nonempty string `prompt`, and optional nonempty `mode` (default
`"default"`; `"all"` is reserved for aggregate metrics). `cf`, `mcf`, and
`probability` items require a dense `choices` array of at least two nonempty
strings and a one-based `answer`; all items in a task must have the same
choice count. `fg` items require a nonempty string `target` and reject
`choices`/`answer`. Item fields not valid for the chosen formulation are
rejected.

Item IDs and normalized prompts must be unique across all splits. Same-split
duplicates fail as duplicate prompts; cross-split prompts fail as held-out
split overlap. Normalization lowercases ASCII letters, trims surrounding
whitespace, and collapses runs of whitespace to one space.

Decontamination follows the Open-R1 8-gram matching pattern: normalized word
n-grams are compared between evaluation splits (`validation` and `test`) and
the combined corpus of the task's `train` split plus
`decontamination_corpus`. With the default `ngram_size = 8`, any shared
eight-word sequence marks the evaluation prompt contaminated; prompts shorter
than the n-gram size produce no n-grams. By default contaminated tasks fail;
`reject_contamination = false` keeps the task and records
`task.contamination_checks`. `sm.eval.decontaminate` exposes the raw report
(`contaminated`, `clean`, `match_count`, `matches` with evaluation/corpus
indices and the matched normalized n-gram, `matched_evaluation_indices`,
`matched_corpus_indices`, counts, and `scope` with evaluated/corpus item
counts, n-gram size, and normalization). Every evaluation item sharing a
matching n-gram with a corpus item is emitted, so the removal list is complete
for all item-to-item coverage rather than recording only the first evaluation
item for an n-gram.

Long-context metadata is explicit so base-model RULER-style evaluations are
never conflated with after-SFT long-context evaluation (ProLong,
arXiv:2410.02660): `long_context = "ruler_style"` requires
`model_phase = "base"`, while `long_context = "after_sft"` requires
`model_phase = "post_training"`. Reports retain both fields.

## Evaluation

`sm.eval.evaluate(task, options)` selects `split = "validation"` or
`"test"`. Evaluating the held-out final `test` split is refused unless
`allow_final_test = true`; the report records `final_test = true`. `train` is
not accepted as an evaluation split. Common options are `split`, `forward`,
`device` (`"cpu"` or `"cuda"`, default `"cpu"`), `provenance`, and
`allow_final_test`. Optional `provenance` accepts `checkpoint`, `step`,
`decay_stage`, and `decay_progress` (in `[0, 1]`). Evaluation runs under
`no_grad`, requires eager execution, and rejects JIT replay.

### Cloze and multiple-choice (`cf`, `mcf`, `probability`)

These formulations use the same sequence log-likelihood scorer:

```lua
sm.eval.evaluate(task, {
  split = "validation",
  forward = function(input_ids) ... end, -- {1,time,vocab} floating logits tensor
  tokenize_choice = function(prompt, choice)
    return prompt_ids, choice_ids
  end,
  normalization = "char", -- "char" (default), "byte", "token", or "none"
  device = "cpu",
})
```

`tokenize_choice` makes the prompt/continuation tokenization boundary explicit.
It returns dense arrays of positive one-based token IDs. For each choice, the
scorer builds the concatenated sequence, calls `forward` with a `{1,time}`
int64 tensor, and sums log-probabilities of the continuation tokens from logits
positions `prompt_length` through `prompt_length + choice_length - 1` (one-based
logits position `prompt_length + j - 1` predicts choice token `j`). Logits must
be finite floating-point `{1,time,vocab}` tensors on the evaluation device;
BF16/FP16 logits are promoted to FP32 before scoring. Only the continuation
logit rows are sliced and gathered with FP64 cross-entropy on the evaluation
device, avoiding materializing the full `time × vocab` logits table in Lua.

The choice score is `sum_logprob / length`, where length is the choice's UTF-8
character count by default, byte count, token count, or `1` for no
normalization. `cf` is the cloze formulation (choices are continuations without
being listed in the prompt); `mcf` is multiple-choice formatting (callers put
the labeled choices in the prompt); `probability` uses the same likelihood
surface and probability metrics. Choice probabilities are a softmax over raw
sequence log-probabilities. Per-item results retain raw/normalized predictions,
gold log-probability/score/probability, and choice details; aggregate metrics
are computed with existing `sm.metrics.accuracy` (normalized and raw) and
`sm.metrics.log_loss` (gold choice probability) plus mean gold log-probability
and normalized score.

### Free-form generation (`fg`)

```lua
sm.eval.evaluate(task, {
  split = "validation",
  forward = function(input_ids) ... end,
  encode = function(prompt) return token_ids end,
  decode = function(generated_token_ids) return text end,
  generation_options = { max_new_tokens = 16, do_sample = false },
  recipe_identity = "decoder-and-extraction-v1", -- required for checkpoint comparison
  extract = function(text) return answer end, -- optional
  seeds = nil, -- optional dense array of nonnegative integers
})
```

`fg` calls `sm.generation.generate` per item. `generation_options` must specify
`max_new_tokens` or `max_length`, and `num_return_sequences` must be `1`
(use `seeds` for repeated samples). The prompt token IDs must be nonempty and
within one-based generation conventions. Decoding receives only the generated
suffix tokens (`sequence[prompt_length + 1 .. end]`). Optional `extract`
post-processes decoded text before scoring.

Set the same `recipe_identity` on comparable runs. Derive it from the decoder,
extraction logic, and any custom processors, criteria, prefix rules, or
external inputs such as a mask or assistant model. Change the identity when
their behavior or artifacts change. Reports without an identity can still be
scored, written, and read.

`exact_match` uses `sm.metrics.exact_match` with the task's
`exact_match_lowercase` flag; `normalized_exact_match` uses the same metric on
normalized extracted text and targets (ASCII lowercase plus whitespace
collapsing); `mean_generated_tokens` reports average suffix length. When
`seeds` is provided, `generation_options.do_sample` must be `true`, no
`generation_options.source` may be supplied, and each seed runs with
`sm.random.key(seed)`. Each run preserves its items and metric/mode rows;
top-level `metrics` aggregate all samples across runs, and `seed_summary`
reports per metric/mode run count, mean, population standard deviation, minimum,
maximum, and spread. Same seed inputs reproduce identical outputs.

## Reports and metric/mode matrix

Every report has `schema = "snowmoon.eval.v1"`, `task` metadata (`name`,
`formulation`, `model_phase`, `long_context`, `exact_match_lowercase`),
`split`, `split_fingerprint`, `final_test`, `provenance`, `settings`, `runs`,
`metrics`, and `seed_summary`. `split_fingerprint` hashes the split's ordered
item IDs, prompts, modes, and choice/answer or target identities.
`settings.encoded_input_identity` hashes the encoded prompt/choice or prompt
token IDs used for scoring, and free-form `settings.generation` records
token IDs (`eos_token_id`, forced/pad IDs), token suppression and bias,
sampling and length settings, stop-behavior presence, and
`encoded_input_identity`. Changing a tokenizer
mapping or EOS/stop behavior therefore cannot compare as the same evaluation
settings. Legacy `snowmoon.eval.v1` JSON reports without `split_fingerprint`
still decode for reading/re-serialization, but `sm.eval.compare` rejects them
with an explicit re-evaluation instruction rather than assuming identity. `metrics` is never collapsed to one scalar: it contains one
row per metric and mode, with `mode = "all"` for the overall aggregate followed
by each item mode in sorted order. Each row records `metric`, `mode`, `value`,
and `count`. Reports are JSON-serializable through `sm.eval.report_json` and
`sm.eval.report_decode`, which validate the report schema.

## Evaluation-quality criteria

`sm.eval.diagnose(options)` evaluates criteria over observations
`{ approach, step, seed, score }`:

- `monotonicity`: per approach, mean score across seeds is nondecreasing across
  sorted steps within `monotonicity_tolerance` (default `0`).
- `low_noise`: at every approach/step group, per-seed score spread
  (`max - min`) is `<= max_seed_spread` (required, explicit).
- `above_random`: at each approach's final step,
  `mean > random_baseline + min_above_random` (strict; margin default `0`).
- `ranking_consistency`: for each pair of approaches, at shared steps, ordering
  differences exceeding `ranking_tolerance` (default `0`) never flip sign.
- `coverage`: requires at least two steps per approach, at least two seeds per
  approach/step group, and at least two shared steps per compared approach
  pair. By default every approach/step group must use the same observed seed
  cohort (reported in `coverage.seed_cohort`); register an explicit
  `seed_cohort = { ... }` option to require that exact sorted unique seed set at
  every decision point, or pass `independent_cohorts = true` to explicitly
  allow disjoint cohorts. Supplying `seed_cohort` together with
  `independent_cohorts` is rejected. When coverage is insufficient,
  `coverage.passed` is `false`, `insufficient_observations` is `true`, overall
  `passed` is `false`, and violation entries identify missing monotonicity,
  low-noise, cohort, or ranking evidence; each ranking pair also reports
  `sufficient`.

`random_baseline` and `max_seed_spread` are required. Duplicate
approach/step/seed observations are rejected. The report includes per-criterion
pass flags, values, and violation lists, and preserves each approach's full
step summaries rather than only an overall average. Negative controls for
noisy seeds, non-monotonic training, random-level performance, and ranking
flips are part of the test fixture.

## Checkpoint comparison

`sm.eval.compare(reference, candidate, options)` compares two
`snowmoon.eval.v1` reports only when task metadata (`name`, `formulation`,
`model_phase`, `long_context`, `exact_match_lowercase`), `split`,
`split_fingerprint` (exact ordered split/item choice/target identity), and JSON
settings (including encoded-input and generation-stop identity) match, and when
their metric/mode matrices have the same keys and sample counts. A same-count
report with different prompts, choices, answers, item IDs, tokenization, or EOS
settings is rejected before metric deltas are computed. Reports lacking
`split_fingerprint` and free-form reports lacking `recipe_identity` require
re-evaluation before comparison. If either report supplies `decay_stage`, both must supply the
same stage; if either supplies `decay_progress`, both must supply it and differ
by at most `decay_progress_tolerance` (default `1e-9`). This enforces comparing
extension checkpoints at equivalent decay stages. The result is
`schema = "snowmoon.eval.compare.v1"` with `reference`, `candidate`, `delta`,
and `count` for every metric/mode row; per-mode rows are retained.

## Reference basis and scope limits

Design and validation reference HuggingFace LightEval's log-likelihood choice
accuracy semantics, OLMES's probability/multiple-choice and exact-match metric
surface, Open-R1's normalized word n-gram decontamination script (default
8-grams), and the Smol Training Playbook's evaluation criteria (monotonicity,
low noise, above-random signal, ranking consistency) and held-out final-test
practice. The deterministic fixtures are generated with NumPy 2.5.4 as an
independent oracle. Deliberately out of scope for this harness version:
few-shot/template engines, remote dataset loaders, judge-based scoring,
bootstrap confidence intervals/pass@k aggregation, and external benchmark
integrations.
