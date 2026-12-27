---
title: "Text generation"
---

```lua
sm.generation.generate(forward, input_ids, options)
```

`sm.generation.generate` runs eager autoregressive decoding over a caller-supplied
logits callback. It supports greedy decoding, multinomial sampling, deterministic
beam search, stochastic beam sampling, and diverse group beam search, with
HuggingFace-style repetition/no-repeat-ngram/minimum-length logits processors,
EOS and padding handling, custom logits processors and stopping criteria,
streaming output callbacks, output scores, and optional incremental KV-cache
inputs.

`input_ids` is an `int32` or `int64` tensor of shape `{batch, prompt_length}`
containing positive one-based token IDs on any supported device. It is not
modified. `forward` is a function called inside `sm.no_grad` as
`forward(ids, context)`. It must return logits on the input device with dtype
`float32` or `bfloat16` and shape `{rows, vocab}` or `{rows, time, vocab}`
(ordinary generation uses the final time position; speculative target forwards
must return the full input time dimension). A forward may instead return a
table `{ logits = ..., cache = ... }` when returning/cropping/reordering a cache
is needed. The vocabulary size and row count must stay constant across
generation steps.

When `use_cache = false` (the default), `ids` contains the full sequence for
every step. When `use_cache = true`, the first call receives the full prompt
and later calls receive only the newest token: `{rows, 1}` for greedy,
sampling, and beam modes, or a single-token+multi-token block for speculative
target verification. The callback owns any caches and should reset them when
`context.first` is true; use one `sm.nn.KVCache` per cached attention layer.
Beam search, beam sampling, diverse group beam search, and constrained beam
search require a `{ logits, cache }` hook with a cache supporting
`reorder(sources)`. After each step, Snowmoon reorders cache rows to the
selected source beams. `sm.nn.KVCache:reorder` accepts one one-based source
row per destination row, including repeat selections when beams share a
prefix. It reorders the populated keys and values while preserving the
cached sequence length. Greedy/sampling forwards may return plain logits
tensor or a cache table; speculative decoding uses `{ logits, cache }` with
`truncate(length)` for target rollback and optional assistant cache tables.

| Context field | Meaning |
| --- | --- |
| `first` | `true` on the first generation step (the first model call). |
| `prompt` | `true` in the streaming prompt callback (step `0`); `false` in generation callbacks and contexts. |
| `step` | One-based generation step (`1..max_new_tokens`). |
| `prompt_length` | Number of prompt tokens. |
| `generated` | Tokens generated before this call (`step - 1`). |
| `length` | Full sequence length before this call (prompt plus generated tokens). |
| `input_length` | Length of the `ids` argument (prompt length on the first call; `1` for later cached calls; full length without cache). |
| `rows` | Number of rows in `ids`: `batch` for greedy, `batch * num_return_sequences` for sampling, `batch * num_beams` for beam modes. Inside group beam logits processors, callbacks receive only the current group's `batch * group_size` rows and `rows` matches that local row count. |
| `batch` | Original prompt batch size. |
| `attention_mask` | Attention mask tensor for the callback's rows (group-local rows inside group beam logits processors; otherwise the full generation rows). |
| `num_beams` / `num_return_sequences` | Effective beam and return counts. |
| `num_beam_groups` | Number of beam groups (`1` unless group beam search is active). |
| `beam_group` | One-based current group inside group beam logits processors; `1` otherwise. |
| `device` | Device of `input_ids`. |

## Options

| Option | Default | Behavior |
| --- | --- | --- |
| `do_sample` | `false` | Use multinomial sampling when `num_beams = 1`. With `num_beams > 1` and `num_beam_groups = 1`, enables stochastic beam sampling unless `temperature = 0` or `top_k = 1` (which select deterministic beam search without consuming randomness). Diverse group beam search does not support `do_sample = true`. |
| `num_beams` | `1` | Beam width. Values greater than `1` enable deterministic beam search, stochastic beam sampling with `do_sample = true`, or diverse group beam search with `num_beam_groups > 1`. Supports `use_cache` with a reorderable `{ logits, cache }` hook. |
| `num_return_sequences` | `1` | Greedy requires `1`. Sampling repeats each batch row this many times. Beam search, beam sampling, and group beam search return this many top hypotheses per batch item and require it to be at most `num_beams`. |
| `num_beam_groups` | `1` | Number of diverse beam groups. Must divide `num_beams` and be at most `num_beams`. Values greater than `1` enable deterministic group beam search (not sampling). |
| `diversity_penalty` | `0` | Nonnegative finite Hamming diversity penalty for group beam search. Requires `num_beam_groups > 1`. For each group after the first, subtracts `diversity_penalty` times the frequency of tokens selected by earlier groups in the same step. |
| `temperature` | `1` | Sampling temperature; zero or a positive finite value representable in FP32. `temperature = 0` or `top_k = 1` selects greedily without consuming randomness (deterministic beam search when `num_beams > 1`). For stochastic beam sampling, temperature warping applies to per-row log-probabilities before cumulative beam scores. |
| `top_k` | `0` | Keep the `top_k` highest-scoring tokens before sampling; `0` disables top-k filtering. In beam sampling, filtering keeps at least `max(2, number_of_eos_ids + 1)` tokens per row. |
| `top_p` | `1` | Keep the smallest sorted prefix whose probability reaches `top_p`; must be in `(0, 1]`. Applied after top-k and in beam sampling keeps at least `max(2, number_of_eos_ids + 1)` highest-scoring tokens per row. |
| `source` | Unset | Required random generator or immutable key for stochastic sampling and stochastic beam sampling. Must be a `sm.random.generator` or `sm.random.key`. Greedy selection consumes no random draws. Keys are folded by generation step for ordinary sampling and by step/draw/row inside beam sampling; generators advance sequentially. |
| `max_new_tokens` | `20` when neither length option is set | Maximum generated tokens, including any EOS token. Nonnegative integer. Takes precedence over `max_length` when both are supplied. |
| `max_length` | Unset | Maximum total sequence length including the prompt; must be at least `prompt_length`. |
| `min_new_tokens` | `0` | Suppress EOS until this many tokens have been generated. Cannot exceed the generated-token budget (or `max_new_tokens`). |
| `min_length` | `0` | Suppress EOS until the full sequence reaches this total length. Cannot exceed the maximum total length. When both minimum options are set, EOS is suppressed until both are satisfied. Requires `eos_token_id` to matter. |
| `eos_token_id` | Unset | Positive one-based token ID or dense array of positive IDs; `false` disables early stopping. A sequence finishes when it generates any EOS ID, including that ID in the output. |
| `pad_token_id` | First EOS ID when EOS is set | Token ID appended to already-finished sampling rows and used to pad shorter beam hypotheses. Must be positive and fit in the vocabulary. Passing `false` is treated as unset, so the EOS default still applies when EOS is configured. |
| `logit_bias` | `{}` | Plain table mapping positive one-based token IDs to finite additive logit biases. Applied first to every processed row before repetition/frequency/presence penalties and all masks; out-of-vocabulary token IDs raise an error when the vocabulary size is checked. Rejected by speculative decoding. |
| `repetition_penalty` | `1` | Positive finite penalty. For every token already present in the prompt plus generated sequence, positive scores are divided by the penalty and negative scores are multiplied by it. |
| `no_repeat_ngram_size` | `0` | Positive integer `n` bans any next token that would repeat an n-gram already present in the prompt plus generated sequence. `1` bans every previously seen token. |
| `frequency_penalty` | `0` | Finite additive penalty in `[-2, 2]` (vLLM/OpenAI-style range). Subtracts `frequency_penalty * count` from each token's score, where `count` is its number of occurrences among **generated tokens only**; prompt tokens are not counted. Negative values reward repetition. |
| `presence_penalty` | `0` | Finite additive penalty in `[-2, 2]`. Subtracts `presence_penalty` once for every token that appears among **generated tokens only**; prompt tokens are not counted. Negative values encourage reuse. |
| `min_tokens_to_keep` | `1` | Positive exact integer; sampling warpers keep at least this many candidate tokens when applying top-k, top-p, typical-p, or min-p filtering. Rejected by speculative decoding. |
| `bad_words_ids` | Unset | Non-empty dense array of non-empty dense arrays of positive one-based token IDs; `false` disables. Length-one entries are banned at every step, except length-one entries equal to an `eos_token_id` (which are ignored, matching HuggingFace). Longer entries ban their final token whenever the preceding prefix matches a suffix of the full prompt plus generated sequence. Duplicate entries are deduplicated. |
| `suppress_tokens` | Unset | Positive one-based token ID or dense array of positive IDs; `false` disables. Suppressed tokens are masked to `-inf` at every generation step (including EOS if listed), after bad-word masks and before forced-token processors. Duplicates are deduplicated. |
| `begin_suppress_tokens` | Unset | Positive one-based token ID or dense array of positive IDs; `false` disables. Like `suppress_tokens`, but applied only on generation step 1 (the first generated token). |
| `forced_bos_token_id` | Unset | Positive one-based token ID; `false` disables. Forces the **first generated token** by setting only that token's processed score to `0` (others `-inf`). Snowmoon applies this at generation step 1 regardless of prompt length; HuggingFace Transformers v4.30/v5 only fires when the decoder input length is 1 (encoder-decoder convention). |
| `forced_eos_token_id` | Unset | Positive ID or non-empty dense array of positive IDs; `false` disables. On the final generated step (when the next token reaches `max_total_length`), sets only the configured token(s) score to `0` (others `-inf`). Applied after minimum-length EOS suppression and bad-word/prefix masks. If configured tokens are not in `eos_token_id`, the budget still ends at the final step. |
| `forced_tokens` | `{}` | Dense array indexed by one-based generated step; each entry is a positive token ID or `false` (no force). Forces the token at matching steps after forced BOS/EOS. Entries beyond the token budget are ignored. Conflicts with `forced_bos_token_id` at step 1, with `forced_eos_token_id` at the final step, or between forced BOS/EOS on a one-token budget raise an error unless the forced tokens agree. |
| `prefix_allowed_tokens_fn` | Unset | Function `(batch_id, input_ids, context) -> allowed` or `false` to disable. Called per row with one-based **original prompt batch ID** (`1..batch`, even for repeated sampling, beam, beam-sampling, and group-beam rows), a contiguous 1-D tensor containing the full prompt plus generated sequence so far on the input device, and the context table. `context.beam_group` and `context.num_beam_groups` identify group-beam passes. `allowed` must be a non-empty dense array of positive token IDs within the vocabulary; an empty result raises an error. All other tokens are masked to `-inf`. |
| `force_words_ids` | Unset | Non-empty dense array of lexical constraints; `false` disables. Each entry is either a phrasal constraint (non-empty dense array of positive token IDs that must occur contiguously in the full prompt plus generated sequence) or a disjunctive constraint (non-empty dense array of such phrases, at least one of which must occur; duplicate alternatives and complete subsets of another alternative are rejected). Enables constrained deterministic beam search and requires `num_beams > 1`, `do_sample = false`, `num_beam_groups = 1`, and `num_return_sequences <= num_beams`. |
| `early_stopping` | `false` | Beam finalization rule for beam search, beam sampling, and group beam search: `true` stops once `num_beams` complete hypotheses exist; `false` uses the length-normalized heuristic; `"never"` keeps searching while a better hypothesis is theoretically possible up to the maximum length. |
| `length_penalty` | `1` | Finite exponent used by beam/beam-sampling/group-beam hypothesis scores: cumulative log probability divided by `sequence_length ^ length_penalty`. The sequence length counts prompt tokens and tokens before a terminating EOS. Positive values favor longer sequences; negative values favor shorter ones. |
| `logits_processor` | Unset | Function or dense array of functions `(input_ids, logits, context) -> logits`, called after the built-in processors and before token selection/warping. `input_ids` is the full sequence tensor. For beam search, beam sampling, and group beam search, `logits` and the returned tensor are processed log-probabilities; otherwise they are processed logits. The result must preserve `{rows, vocab}` shape, device, and a `float32`/`bfloat16` dtype. In group beam search the processors run once per group per step with group-local `input_ids` and logits (`batch * (num_beams / num_beam_groups)` rows) and `context.beam_group`. |
| `stopping_criteria` | Unset | Function or dense array of functions `(input_ids, context) -> boolean`, called after each appended token; any `true` stops generation globally. `input_ids` is the updated full sequence and `context` uses the post-step values (`generated = step`, `length = prompt_length + step`). |
| `row_stopping_criteria` | Unset | Function or dense array of functions `(input_ids, context) -> dense array of booleans` with one entry per output row, for greedy/sampling only (`num_beams = 1`). Called after each appended token when global `stopping_criteria` did not stop; `true` marks that row finished, so later steps append `pad_token_id` for it while remaining rows continue. Callbacks are OR-aggregated, returns are strictly validated, and all rows finished ends generation (no EOS required). Rejected with beam modes. |
| `output_beam_indices` | `false` | Include `result.beam_indices`, an `int64` tensor with the same shape as `result.sequences`; requires `num_beams > 1`. Prompt/padding/synthetic-EOS positions are `0`; generated positions are one-based source beam row IDs (`1..batch * num_beams`). See **Beam indices** below. |
| `assistant_model` | Unset | Optional draft-model forward function for greedy assisted/speculative decoding (batch size 1; see **Speculative decoding** below). |
| `num_assistant_tokens` | `5` | Positive integer draft block size for `assistant_model`; capped by the remaining token budget. Requires `assistant_model`. |
| `streamer` | Unset | Optional table with `put = function(value, context)` and optional `["end"] = function(context)` (use bracket syntax because `end` is a Lua keyword), or `false` to disable. `put` receives the original prompt tensor before generation (shape `{batch, prompt_length}`, `context.prompt = true`, `context.step = 0`) and then the appended token column `{rows, 1}` after every generated step (including pad tokens for finished rows; post-step context). `end` runs once after generation (including a zero-token budget). Rejected when `num_beams > 1`, including constrained/beam-sampling/group-beam modes. |
| `output_scores` | `false` | Include `result.scores`, one `float32` tensor per generated step on the input device. Greedy scores are processed logits; sampling scores are processed logits before `sm.sample_token` temperature/top-k/top-p filtering; beam search scores are processed log-probabilities; beam sampling scores are warped processed log-probabilities after built-ins/custom processors and before cumulative beam scores; group beam scores are per-row processed log-probabilities after automatic diversity and built-ins/custom processors. Shape is `{rows, vocab}` with `rows` equal to `batch` for greedy, `batch * num_return_sequences` for sampling, and `batch * num_beams` for beam modes. |
| `use_cache` | `false` | Pass only the newest token after the prompt so a callback can reuse KV caches. Supported for greedy, sampling, beam search, beam sampling, group beam search, and constrained beam search; beam modes require `{ logits, cache }` with `reorder(sources)` and reorder rows to selected source beams after each step. |
| `attention_mask` | Unset | Optional `{batch, prompt_length}` `float32` or `bool` tensor on the input device. Snowmoon convention: zero marks a valid position and nonzero blocks it. Generation does not interpret the mask; it repeats/reorders rows with the model batch and appends zero (valid) columns for generated tokens, exposing the full mask in `context.attention_mask` (or group-local rows in group beam logits processors). |

## Per-row stopping criteria

`row_stopping_criteria` extends Snowmoon's global `stopping_criteria` to
independent output rows for greedy and sampling generation (including repeated
sampling rows `batch * num_return_sequences`). Each callback receives the
updated full sequence tensor and post-step context and must return a dense array
of booleans with exactly one entry per row. Callbacks in an array are
OR-aggregated; every callback is evaluated on every step until the loop stops.
Global `stopping_criteria` is checked first; if it stops generation, row
callbacks are not called on that step. Callback errors and malformed/non-boolean
or wrong-length results fail atomically.

A `true` entry marks that row finished after its current token is retained;
subsequent steps append `pad_token_id` for that row (an error is raised if a
finished row needs padding while `pad_token_id` is unset). Generation ends when
all rows are finished, even when `eos_token_id` is unset, or when the normal
token budget/global stopping criteria fire. If all rows stop on the same step,
no pad token is required because the loop exits immediately. Beam modes
reject `row_stopping_criteria` (`num_beams > 1`).

HuggingFace Transformers v4.30/v5 `StoppingCriteria` callbacks return one
boolean for the whole batch (any criterion stopping generation globally);
vLLM exposes per-request stop strings/token IDs in asynchronous outputs rather
than a per-row Lua callback. Snowmoon's `row_stopping_criteria` is therefore a
documented synchronous extension on top of its existing global
`stopping_criteria`, with the same strict validation and eager semantics.

## Beam indices

Setting `output_beam_indices = true` with a beam mode (`num_beams > 1`)
attaches `result.beam_indices`, an `int64` tensor on the input device with
the same `{rows, sequence_length}` shape as `result.sequences`. Prompt columns
and padding/synthetic-EOS columns contain `0`; each generated token column
contains the one-based global source beam row (`1..batch * num_beams`) from
which that token step was selected. For beam search, beam sampling, diverse
group beam search, and constrained beam search, active beam histories follow
the selected source rows through gather/reordering steps; completed EOS
hypotheses retain the parent source index for their EOS transition, and a
budget-zero result has shape `{returned_rows, 0}`. `beam_indices` is omitted
when the option is false. Multiprompt batches use global row IDs across the
batch (`batch_index * num_beams + beam_index` in one-based arithmetic), not
per-batch-local indices.

HuggingFace Transformers documents `beam_indices` as shape
`(batch * num_return_sequences, sequence_length)` with zero-based global beam
row IDs and `-1` padding during beam finalization. Snowmoon keeps one-based
row IDs (engine convention), uses `0` for prompt/padding/synthetic-EOS
positions, produces all returned rows at uniform sequence width, and supports
beam sampling/diverse groups/constrained beams with the same history
convention. Fixture
`tests/fixtures/generation_beam_indices.lua` is an independent Python reference
implementing Snowmoon determinism, EOS finalization, padding, and history
reordering for standard beam search; generation tests also check beam
sampling, group, constrained, budget-zero, and validation invariants on CPU and
CUDA. Cached beam reordering is supported through the `{ logits, cache }`
`reorder(sources)` hook and `sm.nn.KVCache:reorder`; cached standard/group/beam
sampling/constrained beam tests compare sequences and logits with uncached beam
runs.

## Speculative decoding

Setting `assistant_model` to a forward function activates greedy assisted
decoding following the candidate/verify loop of HuggingFace Transformers
v4.30.2 `_assisted_decoding`. Each iteration drafts up to
`num_assistant_tokens` tokens (default `5`, capped by the remaining budget)
using greedy `argmax` over `assistant_model`'s last-position logits, stopping
early when a draft token is an EOS token. The target forward then evaluates the
draft block and returns logits for every input position; Snowmoon accepts the
longest matching draft prefix, appends the target's next token (a replacement
on mismatch or bonus token on full acceptance), and stops immediately when an
accepted token is EOS or the budget is exhausted. Output sequences and
`output_scores` logits match plain greedy generation for the same target model.

Supported scope is intentionally strict: batch size 1, greedy decoding only
(`do_sample = false` or temperature 0/top-k 1), `num_beams = 1`,
`num_return_sequences = 1`, optional `attention_mask`, and `output_scores`.
Streaming, custom/stopping criteria, logits processors, built-in repetition/
frequency/presence/no-repeat penalties, bad words/forced tokens/constraints,
and `logit_bias`, `min_length`/`min_new_tokens`/`suppress_tokens`/`begin_suppress_tokens`/`min_tokens_to_keep` are rejected with explicit errors.
`assistant_model` receives the full accepted-plus-draft candidate sequence on
each draft call and may return either a `{1, time, vocab}` / `{1, vocab}`
logits tensor or `{ logits = ..., cache = ... }` for incremental assistant
caching.

Target forward hook: a speculative target must return logits shaped
`{1, time, vocab}` with `time == input_length` for multi-token inputs (a 2D
last-position tensor is rejected). With `use_cache = true` it must return
`{ logits = ..., cache = ... }` where `cache` is a function or an object with
`truncate(length)` (for example `sm.nn.KVCache`). Snowmoon feeds the full
accepted-plus-draft sequence on the first cached call and then the unprocessed
latent suffix (the last accepted token plus new drafts) on later calls, passes
full-sequence attention masks, crops the returned cache to
`accepted_sequence_length - 1` after verification so rejected drafts are
discarded, and passes `context.cache_length`, `context.speculative = true`,
`context.speculative_role = "target"`, and `context.speculative_draft_tokens`.
Assistant calls carry `context.speculative_role = "assistant"`,
`context.speculative_draft_index`, and `context.cache_length`; assistant cache
tables are also cropped to the accepted processed prefix. `use_cache = false`
uses stateless full-sequence target evaluation.

Snowmoon hooks differ from HuggingFace v4.30.2's assisted decoding in several
deliberate ways: Snowmoon exposes a forward-function protocol instead of model
objects/tokenizers, uses a fixed `num_assistant_tokens` option instead of the
persistent adaptive `assistant_model.max_assistant_tokens` heuristic, requires
an explicit `{ logits, cache }` table to crop target KV cache rather than
introspecting model `past_key_values`, and limits this phase to greedy batch-1
decoding. Tests in `tests/generation_test.lua` cover stateless and cached
targets, stateless/cached assistants, mismatches/partial acceptance, EOS and
budget caps, logits parity with greedy generation, KVCache attention parity,
context hooks, and validation on CPU/CUDA/Modal.

## Streaming output

`streamer` provides synchronous token streaming for greedy and sampling
generation (`num_beams = 1`). Prompt tokens are emitted first through
`streamer.put(input_ids, context)` using the original `{batch, prompt_length}`
prompt tensor on the input device/dtype and a context with `prompt = true`,
`step = 0`, `generated = 0`, `length = input_length = prompt_length`, and
`rows = batch`. After every generated step, the engine appends the selected
column and calls `streamer.put(tokens, context)` with a `{rows, 1}` tensor on
the input device/dtype (including any `pad_token_id` appended for already
finished rows and the EOS token on the step it is emitted). Its context has
`prompt = false` and post-step fields (`step`, `generated = step`,
`length = prompt_length + step`, expanded `rows`, mask, and so on). Finally,
`streamer.end(context)` is called once after normal completion, including
`max_new_tokens = 0` (where only the prompt callback and end callback occur).
`end` is optional; exceptions raised by callbacks propagate and do not trigger
`end` afterward.

This mirrors HuggingFace Transformers `BaseStreamer` (`put`/`end`, prompt
emitted before decoding, generated tokens emitted step by step, and streamer
rejected for beam search in v4.30.2 and v5.27.1). Snowmoon passes device token
tensors directly and adds a context argument; HuggingFace passes CPU tensors and
no context. vLLM's asynchronous per-request output generator and KerasHub
`CausalLM.generate` have no equivalent synchronous callback streamer and are
not modeled here. Streaming is not supported with beam search, beam sampling,
diverse group beam search, or constrained beam modes; assisted/speculative
generation hooks remain future G3 work.

## Beam sampling## Beam sampling

Stochastic beam sampling runs when `do_sample = true`, `num_beams > 1`, and
`num_beam_groups = 1`, provided `temperature > 0` and `top_k ~= 1`. It requires
a random `source` and `num_return_sequences <= num_beams`. At each step it
computes log-probabilities, applies built-in and custom processors, then applies
the sampling warpers per row (`temperature`, `top_k`, `top_p`, keeping at least
`max(2, number_of_eos_ids + 1)` tokens for top-k/top-p filtering). It adds the
running beam scores and samples `2 * num_beams` distinct beam-vocabulary
candidates per batch item without replacement from the flattened distribution.
Candidates are sorted by descending combined score (ties by lower flat index),
and the usual beam rules apply: EOS candidates among the top `num_beams` are
recorded as complete hypotheses, and the top `num_beams` non-EOS candidates
continue; `early_stopping`, `length_penalty`, and output padding follow beam
search. If filtering leaves fewer positive-probability candidates than required,
remaining slots are filled deterministically by flat index (their scores are
effectively `-1e9` and are normally not retained).

This is a Snowmoon-defined combination of HuggingFace-style building blocks:
per-row sampling warpers and sampled continuation selection without replacement
follow modern Transformers beam sampling, while Snowmoon keeps its single-search
top-hypothesis beam scorer, full-sequence length normalization, and EOS output
layout. HuggingFace Transformers v4.30's `beam_sample` instead runs independent
repeated searches for `num_return_sequences` and starts all beams with score
zero; Transformers v5 tracks finished beams separately and normalizes by
generated length. Deterministic beam search remains the `do_sample = false`
mode.

## Diverse group beam search

When `num_beam_groups > 1` (and `do_sample = false`), `num_beams` is divided into
groups of `group_size = num_beams / num_beam_groups`. Only the first beam in each
group starts active. Each step runs the model once for all beams, then processes
groups in order: the group's log-probabilities are adjusted by the automatic
Hamming diversity penalty against tokens selected by earlier groups in the same
step, passed through the built-in processors and group-local custom logits
processors, and reduced to `2 * group_size` candidates. Complete hypotheses
share the batch's beam-hypothesis pool (capacity `num_beams`); the top
`group_size` non-EOS candidates refill the group. This mirrors HuggingFace
Transformers v4.30 group beam search / `HammingDiversityLogitsProcessor` with
one-step Hamming penalty (`diversity_penalty`), rather than Fairseq's cumulative
or discounted group diversity. Group search cannot be combined with sampling,
beam caching, or `diversity_penalty > 0` with a single group.

## Constraints, forced tokens, and prefix masking

Built-in score processors run in this order (group beam search prepends its
automatic Hamming diversity penalty):

1. `logit_bias` additive per-token biases.
2. `repetition_penalty` over the full prompt plus generated sequence
   (sign-dependent multiplicative penalty).
3. `frequency_penalty` then `presence_penalty` over generated tokens only
   (additive penalties; prompt tokens are excluded).
4. `no_repeat_ngram_size` over the full prompt plus generated sequence.
5. `bad_words_ids` (static single-token bans and conditional suffix-prefix bans).
6. `suppress_tokens` every step, then `begin_suppress_tokens` on step 1.
7. `min_length` / `min_new_tokens` EOS suppression.
8. `prefix_allowed_tokens_fn` masking.
9. `forced_bos_token_id`, then `forced_eos_token_id`, then `forced_tokens` at the
   matching step.
10. Custom `logits_processor` callbacks.

Forced-token processors replace the row's processed score distribution with `0`
on the forced token(s) and `-inf` elsewhere, so they run after and override
bad-word, minimum-length, and prefix masks at their step; custom processors run
after forced processors and can override them again. Conflicts between the
forced options themselves are validated before generation as described in the
options table. A padding/constraint combination that masks every finite token
(for example banning every token with `bad_words_ids`, or a prefix callback whose
allowed tokens are all already masked) fails with a finite-maximum error unless a
later forced-token processor restores a token. Single-token EOS entries in
`bad_words_ids` are ignored, while longer sequences may still ban an EOS token as
their final token. Optional prefix callbacks receive a tensor copy/view of the
current full sequence rather than a Lua array.

## Constrained beam search

`force_words_ids` runs deterministic beam search with lexical-constraint state
machines modeled on HuggingFace Transformers v4.30: each beam tracks completed
constraints and in-progress prefix progress, candidate beams are ranked by a
constraint-progress bank and score with round-robin bank allocation, and
constraint-advancing tokens are injected as additional candidates. Constraints
are matched against the entire prompt-plus-generated token sequence, so a
constraint already present in the prompt is immediately satisfied. EOS
hypotheses are accepted only when all configured constraints are complete.

When fewer than `num_return_sequences` complete hypotheses satisfy all
constraints by the end of the budget, Snowmoon fills the remaining slots with the
highest-scoring unsatisfied beams (matching the fallback behavior of the
HuggingFace constrained scorer) rather than failing. Constrained beam
`output_scores` follow Snowmoon's standard beam convention (processed
log-probabilities before cumulative beam scores); HuggingFace v4.30 constrained
beam stores combined beam scores there. `force_words_ids` is deterministic only
and cannot be combined with sampling, beam sampling, group beam search, or
`use_cache = true`. Arbitrary user-defined constraint state machines, regex/JSON
schema/FSM grammar constraints (Outlines/llguidance/vLLM-style structured
outputs), and prefix-allowed callbacks integrated with constrained beam bank
advancement beyond the standard processor order are not bundled.

## Results and stopping

`generate` returns a table:

- `sequences`: an `int32`/`int64` tensor on the input device, matching
  `input_ids` dtype, with shape `{output_rows, total_length}`. `output_rows` is
  `batch` for greedy, `batch * num_return_sequences` for sampling, and
  `batch * num_return_sequences` for beam search, beam sampling, and group beam
  search. Rows are ordered by original batch item, then return sequence. Finished
  sampling rows receive `pad_token_id` until all rows finish or generation stops.
  Beam modes return the top length-normalized hypotheses per batch item, pad
  shorter hypotheses with `pad_token_id`, and insert the first EOS token where a
  shorter hypothesis ends. Output stops as soon as all rows/beam batches finish,
  a stopping criterion returns true, or the token budget is exhausted.
- `scores`: present only when `output_scores = true`; a dense Lua array of
  per-step `float32` tensors with shape `{rows, vocab}` as described in the
  option table.
- `sequences_scores`: beam search, beam sampling, group beam search, and constrained beam search only; a
  `float32` tensor of shape `{output_rows}` containing the length-penalized
  scores used to select each returned hypothesis.

See **Constraints, forced tokens, and prefix masking** above for the complete
processor order. Group beam search additionally applies the automatic Hamming
diversity penalty before all built-in processors for groups after the first.
Sampling uses `sm.sample_token` semantics (greedy when `temperature = 0` or
`top_k = 1`; ties favor lower token IDs). Beam sampling uses the warper semantics
described above. Logits and processed scores must have a finite maximum in every
row and cannot contain NaN; an all-masked row raises an error containing
`finite maximum`.

## Examples

```lua
local sm = require("snowmoon")

local next_tokens = { 2, 3, 1, 2 }
local function forward(ids, context)
    local shape = ids:shape()
    local target = next_tokens[context.step]
    local values = {}
    for row = 1, shape[1] do
        for token = 1, 3 do
            values[(row - 1) * 3 + token] = token == target and 5 or 0
        end
    end
    return sm.tensor(values, { shape[1], 3 }, { dtype = "float32" })
end

local prompt = sm.indices({ 1 }, { 1, 1 }, { dtype = "int64" })
local output = sm.generation.generate(forward, prompt, { max_new_tokens = 4 })
local row = output.sequences:to_table()[1]
local text = {}
for index = 1, #row do text[index] = tostring(tonumber(row[index])) end
print(table.concat(text, " ")) -- 1 2 3 1 2
```

```text
1 2 3 1 2
```

Sampling requires an explicit random source:

```lua
local rng = sm.random.generator(1337)
local samples = sm.generation.generate(forward, prompt, {
    max_new_tokens = 8,
    do_sample = true,
    source = rng,
    temperature = 0.8,
    top_k = 3,
    top_p = 0.9,
    num_return_sequences = 2,
})
```

With a causal attention model and `sm.nn.KVCache`, keep the cache beside the
callback and reset it on `context.first`:

```lua
local caches
local function cached_forward(ids, context)
    if context.first then
        caches = {
            sm.nn.KVCache({
                batch = context.rows, heads = 2, key_depth = 4, capacity = 64,
                device = context.device,
            }),
        }
    end
    -- Replace with your model call using the current token chunk and caches.
    local hidden = model(ids, caches[1])
    return head(hidden)
end
local output = sm.generation.generate(cached_forward, prompt, {
    max_new_tokens = 32, use_cache = true, eos_token_id = 2, pad_token_id = 1,
})
```

Beam search returns the best length-normalized hypotheses and includes their
scores. The callback receives full beam-expanded sequences on every step:

```lua
local beam = sm.generation.generate(forward, prompt, {
    max_new_tokens = 4,
    num_beams = 3,
    num_return_sequences = 2,
    length_penalty = 1.0,
    early_stopping = false,
    output_scores = true,
})
```

Stochastic beam sampling uses the same full-sequence beam callback and adds a
random source and optional sampling warpers:

```lua
local beam_samples = sm.generation.generate(forward, prompt, {
    max_new_tokens = 4,
    num_beams = 3,
    num_return_sequences = 2,
    do_sample = true,
    source = sm.random.generator(1337),
    temperature = 0.8,
    top_k = 4,
    top_p = 0.95,
})
```

Diverse group beam search divides the beams into groups and penalizes sharing
the same next token with earlier groups at a step:

```lua
local diverse = sm.generation.generate(forward, prompt, {
    max_new_tokens = 4,
    num_beams = 4,
    num_beam_groups = 2,
    diversity_penalty = 1.5,
    num_return_sequences = 2,
})
```

## Scope

Generation is eager Lua host orchestration and is unavailable inside `sm.jit`
captures or replay. The callback is responsible for model execution, any KV
cache lifecycle, and encoder-decoder memory (capture encoder outputs in a
closure and call the decoder over decoder prefix tokens). Beam search, beam
sampling, group beam search, and constrained beam search support both
full-sequence scoring and reorderable cached scoring, and group/constrained
beam search are deterministic only (diverse group beam search does not combine
with stochastic beam sampling, matching HF v4.30). Beam indices and greedy
assisted/speculative decoding are supported within the documented limits.
Arbitrary grammar/structured-output constraints (JSON-schema/regex/FSM
backends such as llguidance, Outlines, or vLLM), custom constraint state
machines, contrastive search, automatic tokenizer wrappers, and multi-GPU
synchronized generation are not bundled. Generation uses tensor operations such as
concatenation, gather/scatter, sort/top-k, cumsum, and categorical sampling, so
backend support follows those operators; CPU and CUDA are covered by the engine
test suite.


Sampling options include `temperature`, `top_k`, `top_p`, `typical_p` (in
`(0, 1]`, default `1`), `min_p` (in `[0, 1)`, default `0`), and `source`.
Typical and min-p filtering are supported by greedy/beam sampling warpers and
the Llama/TinyStories/GPT-2 CLIs expose `--typical-p`. The CLIs accept
`--precision float32`, `--precision float64` (CPU or CUDA model parameters/KV
cache), and CUDA `bfloat16`/`bfloat16_activations`. GPT-2 also supports
deterministic AdamW training/resume via `examples/gpt2/train.lua`.


The Llama and TinyStories generation CLIs accept repeatable `--stop-string TEXT`
options: generation stops when the decoded generated text (after the prompt)
contains a stop string, and output is truncated immediately before its first
occurrence. They also accept `--context N` to override the loaded model's
context length; the override must be a positive exact integer within the
model's `max_position_embeddings` / `max_positions` limit and bounds the KV
cache and generation horizon.
