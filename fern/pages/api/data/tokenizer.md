---
title: "Text tokenizers"
---

```lua
sm.tokenizer.BPE(options)
sm.tokenizer.WordPiece(options)
sm.tokenizer.train_bpe(texts, options)
sm.tokenizer.train_wordpiece(texts, options)
sm.tokenizer.load_bpe(vocab_path, merges_path, options)
sm.tokenizer.load_wordpiece(vocab_path, options)
sm.tokenizer.load_sentencepiece(model_path, options)
sm.tokenizer.SentencePiece(state)
sm.tokenizer.from_pretrained(directory, options)
```

Tokenizers operate on Lua strings and return Snowmoon token IDs as **one-based**
integers, matching `sm.nn.Embedding`, `cross_entropy`, and the rest of the
engine. Vocabulary IDs are also one-based: pass a dense array of token strings
or a table mapping each token string to a dense one-based integer ID. BPE and
WordPiece expose `encode`, `encode_batch`, `decode`, `decode_batch`,
`tokenize`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `token_to_id`,
`id_to_token`, `vocab_size`, `get_vocab`, `state_dict`,
`prepare_load_state_dict`, and `load_state_dict`. `encode_batch` for BPE, WordPiece, and SentencePiece supports both the legacy
array-of-ID-arrays return and structured batch encoding with padding,
truncation, attention masks, token-type IDs, and tensors on a selected device
(see **Batch encoding** below). SentencePiece models also expose
SentencePiece-specific piece score, type, special-ID, and normalization methods
described below. `state_dict` tables work with `sm.checkpoint.save`/`load`, and
passing a saved state table directly to `BPE(state)`, `WordPiece(state)`, or
`SentencePiece(state)` reconstructs the tokenizer, including saved flags and
SentencePiece model/normalizer metadata.

## Byte-level BPE

`sm.tokenizer.BPE(options)` builds a byte pair encoding tokenizer.

| Option | Default | Behavior |
| --- | --- | --- |
| `vocab` | Required | Token array or token-to-one-based-ID map. |
| `merges` | `{}` | Ordered array of `"first second"` strings or `{first, second}` pairs. Both tokens and the concatenated result `first .. second` must already exist in the vocabulary. Earlier merges have higher priority; duplicate pairs are rejected. |
| `byte_level` | `true` | Use the reversible GPT-2 byte-to-Unicode alphabet. Set `false` to run BPE over UTF-8 codepoints directly. |
| `lowercase` | `false` | Lowercase input text before pre-tokenization (ASCII, Latin, Greek, and Cyrillic ranges). |
| `add_prefix_space` | `false` | Prefix the first text segment with a space when it does not begin with whitespace. |
| `add_bos_token` / `add_eos_token` | `false` | Wrap `encode` output with `bos_token` / `eos_token` when special tokens are enabled. |
| `unk_token` / `bos_token` / `eos_token` | `"<|endoftext|>"` | Named tokens resolved against the vocabulary. Missing tokens are only allowed when not required by the options. `false` disables a named token. |
| `special_tokens` | `{}` | Token strings appended to the vocabulary if missing and treated as atomic raw special tokens during encode/decode. |
| `added_tokens` | `{}` | Added-token strings or `{ content = ..., special = ..., normalized = ..., lstrip = ..., rstrip = ..., single_word = ... }` tables appended if missing and matched atomically. See **Added tokens** below. |

Byte-level BPE mirrors GPT-2's pre-tokenization: contractions (`'s`, `'t`,
`'re`, `'ve`, `'m`, `'ll`, `'d`), runs of letters, numbers, or other
non-whitespace characters with an optional leading ASCII space, and whitespace
runs are split before BPE merges, so merges never cross pre-token boundaries.
`tokenize` returns token strings; `encode` maps them to IDs and validates
`max_length`/`truncation` options (`add_special_tokens`, `max_length`,
`truncation`). `decode` accepts `{ skip_special_tokens = true }` and replaces
invalid UTF-8 byte sequences with U+FFFD when decoding byte-level tokens.

`sm.tokenizer.train_bpe(texts, options)` trains a BPE tokenizer deterministically
from an array of strings or a Lua iterator. Options are `vocab_size` (required),
`min_frequency` (default `2`), `special_tokens`, `byte_level` (default `true`),
`lowercase`, `add_prefix_space`, and the named token/add-special options above.
Byte-level training starts with `special_tokens` first, then the 256 mapped byte
symbols in byte order, then merged tokens in merge order; non-byte training
starts with the observed UTF-8 symbols sorted lexicographically. Merges are
selected by weighted pair frequency with deterministic tie-breaking. Training
stops at `vocab_size` or when no pair reaches `min_frequency`. The training
loop rescans the unique pre-token words per merge, which is intended for
moderate corpora.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.train_bpe(
    { "low lower lowest", "newer wider", "low lower" },
    { vocab_size = 266, min_frequency = 2, lowercase = true,
      special_tokens = { "<|endoftext|>" } })
local ids = tokenizer:encode("Low lower widest")
local text = tokenizer:decode(ids)
local limited = tokenizer:encode("Lower lower", { max_length = 4 })
```

## WordPiece

`sm.tokenizer.WordPiece(options)` implements BERT-style basic tokenization and
WordPiece longest-match-first tokenization.

| Option | Default | Behavior |
| --- | --- | --- |
| `vocab` | Required | Token array or token-to-one-based-ID map. |
| `do_lower_case` | `true` | Lowercase tokens during basic tokenization. |
| `strip_accents` | `do_lower_case` | Strip common Latin, Greek, and Cyrillic accents and combining marks. Set `false` to preserve accents. |
| `tokenize_chinese_chars` | `true` | Split CJK characters into individual tokens. |
| `never_split` | `{}` | Literal token strings emitted without splitting or normalization. |
| `max_input_chars_per_word` | `100` | Words longer than this many Unicode characters become `unk_token`. |
| `unk_token` / `sep_token` / `pad_token` / `cls_token` / `mask_token` | `[UNK]`, `[SEP]`, `[PAD]`, `[CLS]`, `[MASK]` | Named vocabulary tokens; `false` disables a token. |
| `bos_token` / `eos_token` | Unset | Optional named tokens. |
| `special_tokens` | `{}` | Additional atomic raw special tokens appended to the vocabulary if missing. |
| `added_tokens` | `{}` | Added-token strings or flagged tables appended if missing and matched atomically. See **Added tokens** below. |

Basic tokenization removes control characters and invalid U+FFFD characters,
normalizes whitespace to spaces, optionally lowercases/strips accents, adds
spaces around CJK characters, and splits punctuation. WordPiece greedily matches
the longest vocabulary subword from the current position, prefixing continuation
pieces with `##`. `encode` adds `[CLS]` before and `[SEP]` after the sequence by
default; pass `{ add_special_tokens = false }` to disable them, and use
`max_length`/`truncation` to bound sequence length. `tokenize` returns the
WordPiece token list without automatic `[CLS]`/`[SEP]`. `decode` joins tokens with
spaces, removes `##` continuation prefixes, and accepts
`{ skip_special_tokens = true }`.

```lua
local sm = require("snowmoon")
local vocab = {
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "hello", "world", "un", "##aff", "##able", "!", ",",
}
local tokenizer = sm.tokenizer.WordPiece({ vocab = vocab })
local ids = tokenizer:encode("Hello, unaffable world!")
assert(ids[1] == 3 and ids[#ids] == 4)
assert(tokenizer:decode(ids, { skip_special_tokens = true }) == "hello , unaffable world !")
```

## WordPiece training

`sm.tokenizer.train_wordpiece(texts, options)` trains a deterministic BERT-style
WordPiece tokenizer from an array of strings or a Lua iterator and returns a
ready-to-use `WordPiece` object. The trainer follows the pair-merge design of
HuggingFace `tokenizers`' `WordPieceTrainer` (a BPE trainer with the continuation
prefix `##`, reinterpreted as WordPiece pieces), using the same preprocessing
as Snowmoon WordPiece inference.

| Option | Default | Behavior |
| --- | --- | --- |
| `vocab_size` | Required | Positive exact integer target vocabulary size. Training stops early if no eligible pair reaches `min_frequency`. Fails if reserved tokens, alphabet pieces, and continuation pieces already exceed the target. |
| `min_frequency` | `2` | Nonnegative exact integer minimum weighted pair count; `0` and `1` are equivalent to allowing count-one pairs. |
| `special_tokens` | `{}` | Array of non-empty reserved special-token strings. Tokens are placed first in the given order; enabled named tokens not already listed are appended after them. |
| `do_lower_case` | `true` | Lowercase words before punctuation splitting and word counting. |
| `strip_accents` | `do_lower_case` | Strip Latin/Greek/Cyrillic accents and combining marks before counting. |
| `tokenize_chinese_chars` | `true` | Split CJK characters into separate words before training and tokenization. |
| `never_split` | `{}` | Array of literal word strings reserved as atomic tokens. They are skipped during training and emitted intact by the returned tokenizer. |
| `max_input_chars_per_word` | `100` | Words longer than this many Unicode code points are excluded from word counts. |
| `unk_token` / `sep_token` / `pad_token` / `cls_token` / `mask_token` | `[UNK]`, `[SEP]`, `[PAD]`, `[CLS]`, `[MASK]` | Named special tokens; `false` disables a role. |
| `bos_token` / `eos_token` | Unset | Optional named special tokens. |
| `initial_alphabet` | `{}` | Array of single Unicode characters forced into the base alphabet even if absent from the corpus. |
| `limit_alphabet` | Unset | Positive exact integer cap on the base alphabet. Must be at least the size of `initial_alphabet`; initial characters are kept first, then characters by descending corpus frequency, then smaller Unicode code point. |

Training behaves as follows:

1. Reserved tokens (`special_tokens`, enabled named tokens, and `never_split`)
   are matched as atomic literals in the raw input and excluded from word counts.
   Their characters therefore do not enter the alphabet unless they also occur in
   non-reserved words. Enabled named tokens are always reserved; pass `false` for
   all named roles and `special_tokens = {}` to train a vocabulary with no special
   tokens.
2. Remaining text is cleaned, normalized, CJK-spaced if enabled, split on
   whitespace and punctuation, and counted as whole words. Words longer than
   `max_input_chars_per_word` are discarded.
3. The base alphabet contains observed characters plus `initial_alphabet`, sorted
   by Unicode code point after applying `limit_alphabet` when set. Continuation
   pieces `##<char>` are created for allowed characters that occur after the
   first character of a counted word, sorted lexicographically.
4. Vocabulary IDs are assigned densely from one in this deterministic order:
   reserved special tokens (given order, then missing enabled named tokens in
   `unk`, `sep`, `pad`, `cls`, `mask`, `bos`, `eos` order), non-special
   `never_split` tokens, base alphabet characters, continuation pieces, then
   merged pieces in merge order.
5. Pair counts are weighted by word frequency over the current symbol sequences.
   The highest-count pair with count at least `min_frequency` is merged; ties are
   broken by smaller first-token ID, then smaller second-token ID. The merged
   token concatenates the two symbols after removing a leading `##` from the
   second symbol. All non-overlapping left-to-right occurrences are replaced and
   the loop repeats until `vocab_size` is reached or no pair qualifies.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.train_wordpiece(
    { "low lower lowest newer wider", "low lower", "hello world",
      "unaffable playing" },
    { vocab_size = 40, min_frequency = 2,
      special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" } })
local tokens = tokenizer:tokenize("lowest unaffable hello")
local ids = tokenizer:encode("lowest unaffable hello")
assert(tokenizer:decode(ids, { skip_special_tokens = true }) == "lowest unaffable hello")
```

The `##` continuation prefix, vocabulary layout, and fixtures are anchored to HuggingFace
`tokenizers` 0.23.3 `WordPieceTrainer` with `BertNormalizer` and
`BertPreTokenizer` (the same Rust trainer was inspected in the 0.20.3 and main
repositories). Snowmoon deliberately sorts continuation pieces and uses token-ID
tie-breaking for reproducibility; HuggingFace's hash-map iteration makes the
ordering of equal-frequency continuation pieces and tied merges vary between
runs. On tie-free fixtures the token set and tokenization output match
HuggingFace. Snowmoon rejects a `vocab_size` smaller than the initial vocabulary,
whereas HuggingFace may return a vocabulary larger than requested without merges;
Snowmoon also rejects `limit_alphabet` smaller than `initial_alphabet` and uses a
deterministic frequency/code-point tie order where HuggingFace uses an unstable
sort. The continuation prefix is fixed to `##`; HuggingFace BPE trainer options
`continuing_subword_prefix`, `end_of_word_suffix`, `max_token_length`, and
progress reporting are not supported. The threshold/binary-search WordPiece
learner from TensorFlow Text/KerasHub (`compute_word_piece_vocabulary`) uses a
different subword-inventory algorithm and is not implemented; its `split`,
`split_on_cjk`, custom `suffix_indicator`, and tunable pruning parameters are not
exposed. The Google BERT `tokenization.py` reference defines WordPiece inference
rather than vocabulary training.

## Added tokens

`added_tokens` entries are strings or tables with these fields:

| Field | Default | Behavior |
| --- | --- | --- |
| `content` | Required | Non-empty token string emitted when the entry matches. |
| `special` | `false` | Whether `decode(..., { skip_special_tokens = true })` omits the token. Named tokenizer tokens and `special_tokens` are always special. |
| `normalized` | `not special` | Match against the tokenizer's normalized text view (BPE `lowercase`; WordPiece cleanup, CJK spacing, lowercasing, and accent stripping) instead of the raw input. |
| `lstrip` / `rstrip` | `false` | Greedily consume whitespace immediately left/right of a match. The consumed whitespace is not included in the emitted token string or decode output. |
| `single_word` | `false` | Require non-word characters (or string boundaries) on both sides; word characters are letters, numbers, and `_`. |

All added tokens are matched atomically before BPE merges or WordPiece matching,
in left-to-right source order; at the same start position the longest match wins.
Constructor IDs are assigned deterministically in this order: base `vocab`,
missing `special_tokens`, then missing `added_tokens`. Tokens already present in
the vocabulary keep their existing ID. Duplicate `added_tokens` entries are
rejected, and marking a token special elsewhere while setting `special = false`
for it is an error. Non-special added tokens are still atomic and decode as their
declared `content`; `special` only controls special-token skipping. Added token
flags are preserved by `state_dict` and checkpoints.

Two deliberate differences from HuggingFace Tokenizers should be kept in mind:
Snowmoon emits the declared `content` for a normalized added token while
matching normalizer-equivalent text, and `lstrip`/`rstrip` token strings never
contain consumed whitespace. Token IDs and decode text otherwise follow the
matching HuggingFace semantics.

## Batch encoding

`tokenizer:encode_batch(texts, options)` encodes an array of strings with either
the legacy behavior or structured batch output:

- With no options, or only the legacy single-sequence options
  (`add_special_tokens`, `max_length`, `truncation`), it returns the legacy array
  of ID arrays: `{ { ... }, { ... } }`.
- When any batch option is supplied (`padding`, `padding_side`,
  `truncation_side`, `pad_token_id`, `pad_to_multiple_of`,
  `return_attention_mask`, `return_token_type_ids`, `return_tensors`, or
  `device`), it returns a table `{ input_ids = ..., attention_mask = ...,
  token_type_ids = ... }`. Fields disabled by options are omitted. Pass
  `{ padding = false }` or `{ return_tensors = "lua" }` to request structured
  output without padding.

| Option | Default | Behavior |
| --- | --- | --- |
| `add_special_tokens` | `true` | Add wrapper special tokens through the tokenizer's `encode` (`[CLS]`/`[SEP]` for WordPiece; enabled BOS/EOS for BPE and SentencePiece). |
| `padding` | `false` | `false`, `nil`, or `"do_not_pad"` disables padding; `true` or `"longest"` pads to the longest truncated row in the batch; `"max_length"` pads to `max_length` (requires `max_length`). |
| `padding_side` | `"right"` | `"right"` appends pad tokens; `"left"` prepends them. Pad tokens have attention mask `0` and token-type ID `0`. |
| `truncation` | `nil` | `true` or `"longest_first"` truncates to `max_length`; `false` or `"do_not_truncate"` disables truncation. When `nil`, supplying `max_length` enables truncation, matching Snowmoon's single-sequence `encode`. Other string strategies are rejected for single-sequence batches. |
| `max_length` | Unset | Positive exact integer total length including wrapper special tokens. Required when truncation is enabled and for `padding = "max_length"`. Truncated content preserves wrapper special tokens. |
| `truncation_side` | `"right"` | `"right"` keeps the first content tokens; `"left"` keeps the last content tokens. Wrapper special tokens are always preserved. |
| `pad_token_id` | Tokenizer `pad_token` / model pad piece | One-based Snowmoon token ID validated against `vocab_size`. Overrides the tokenizer pad token. WordPiece uses its named `pad_token` when available, BPE has no named pad token property, and SentencePiece uses its `<pad>` control piece when present; otherwise padding requires an explicit `pad_token_id`. |
| `pad_to_multiple_of` | Unset | Positive integer; requires padding. Rounds the padded target length up to a multiple. When `max_length` is also used, `max_length` must be a multiple of this value. |
| `return_attention_mask` | `true` | Boolean; returns `attention_mask` with `1` for real tokens (including wrapper specials) and `0` for padding. |
| `return_token_type_ids` | `true` | Boolean; returns all-zero `token_type_ids` of the padded length for single sequences. |
| `return_tensors` | `"lua"` | `false`, `nil`, or `"lua"` returns nested Lua tables; `"tensor"` returns Snowmoon `int64` tensors of shape `{batch, padded_length}`. Variable-length rows without padding cannot be converted to tensors and raise an error. |
| `device` | `"cpu"` | Only valid with `return_tensors = "tensor"`; selects a Snowmoon device (`cpu`, `cuda`, `metal`, or `rocm`) for all returned tensors. |

Only a dense non-empty array of text strings is accepted in structured mode.
Batch encoding follows HuggingFace `tokenizers`' padding/truncation pipeline and
Transformers fast/slow conventions for longest/max-length padding, left/right
sides, attention masks, and single-sequence token-type IDs. Fixtures in the
engine are generated with HuggingFace tokenizers 0.23.3 for both WordPiece and
BPE, including mask, truncation-side, padding-side, no-special-token, empty-text,
and `pad_to_multiple_of` cases; SentencePiece batch fixtures combine actual
SentencePiece 0.2.3 encode outputs with a Python reference for the same
padding/truncation/mask/tensor contract. Deliberate contract details and differences:

- Snowmoon exposes explicit one-based `pad_token_id` instead of a mutable
  tokenizer-level `pad_token` property, and BPE padding always requires an
  explicit ID.
- Snowmoon returns both attention masks and token-type IDs by default for both
  tokenizer kinds; pass `return_attention_mask = false` or
  `return_token_type_ids = false` to omit them. Fast HuggingFace tokenizers can
  return zero token-type IDs even with `add_special_tokens = false`, while slow
  Transformers v4.30 raises an error for that combination; Snowmoon follows the
  fast all-zero behavior.
- If `padding = "max_length"` is combined with a longer row and truncation is
  explicitly disabled, Snowmoon raises an error instead of leaving over-long rows
  unpadded as Transformers can. If truncation is enabled, `max_length` smaller
  than the wrapper special tokens raises an error instead of HuggingFace
  tokenizers' warning/empty-sequence fallback.
- `pad_to_multiple_of` requires `max_length` to be an exact multiple when both
  are active, avoiding outputs longer than `max_length` (Transformers v4.30
  raises too; newer Transformers/tokenizers rounds up).
- `return_tensors` accepts Snowmoon's Lua/tensor formats rather than `"pt"`,
  `"np"`, or `"tf"`. KerasHub/TensorFlow Text's `sequence_length` dense option is
  not used here: it truncates from the front and right-pads with a fixed pad value
  without separate attention/token-type outputs, whereas Snowmoon separates
  padding/truncation options and returns masks and types.
- Sentence-pair encoding, overflowing windows, stride, offsets/special-token
  masks, `return_length`, and tokenizer-level dynamic padding state are not
  bundled.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.train_wordpiece(
    { "low lower lowest", "hello world" },
    { vocab_size = 32, min_frequency = 1,
      special_tokens = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" } })
local batch = tokenizer:encode_batch({ "low lower", "hello" }, {
    padding = "max_length", truncation = true, max_length = 8,
    return_tensors = "tensor", device = "cpu",
})
assert(batch.input_ids:shape()[1] == 2 and batch.input_ids:shape()[2] == 8)
assert(batch.attention_mask:shape()[2] == 8)
assert(batch.token_type_ids:shape()[2] == 8)
```

## SentencePiece models

`sm.tokenizer.load_sentencepiece(model_path, options)` reads a SentencePiece
protobuf `.model` file directly from disk and returns a SentencePiece tokenizer
supporting **UNIGRAM**, **BPE**, **WORD**, and **CHAR** model types. `options` accepts only `add_bos_token` and `add_eos_token` booleans
(default `false`); enabling either requires a matching CONTROL piece in the
model. `sm.tokenizer.SentencePiece(state)` reconstructs a tokenizer from a saved
state dict. Model file IDs are dense zero-based IDs converted to Snowmoon's
**one-based** IDs; `state_dict`/`load_state_dict`, `prepare_load_state_dict`
(including binary precompiled charsmap data), and `sm.checkpoint.save`/`load`
are supported.

Supported model contents and behavior:

- **Protobuf loading and validation.** Parses `ModelProto` pieces, scores,
  piece types (`normal`, `unknown`, `control`, `user_defined`, `unused`, `byte`),
  the used `TrainerSpec` fields (`model_type`, `byte_fallback`,
  `treat_whitespace_as_suffix`, special piece names, `unk_surface`), and
  `NormalizerSpec` fields (name, precompiled charsmap, `add_dummy_prefix`,
  `remove_extra_whitespaces`, `escape_whitespaces`). Malformed protobufs,
  duplicate/empty/null pieces, non-finite scores, invalid types, missing
  `unknown` pieces, invalid byte pieces, and unsupported model types fail with
  explicit errors. All four SentencePiece model types (`UNIGRAM`, `BPE`,
  `WORD`, and `CHAR`) are accepted.
- **Normalization.** Applies SentencePiece normalization in the inspected C++
  order: user-defined-symbol prefix protection, precompiled charsmap lookup via
  the Darts double-array trie when present (supporting real `nmt_nfkc` models),
  UTF-8 fallback with U+FFFD replacement, ASCII-space rewriting with
  `escape_whitespaces`, leading/trailing/duplicate-space removal,
  `add_dummy_prefix` as a prefix or suffix under `treat_whitespace_as_suffix`,
  and U+2581 (`▁`) whitespace escaping. `normalize(text)` exposes the normalized
  form for diagnostics.
- **Model-specific encoding.** All models encode the normalized string and
  then apply SentencePiece's processor-level unknown-run merging/byte fallback.
  - **UNIGRAM:** exact optimized Viterbi scoring with normal piece scores,
    user-defined score `0.1 * (byte_length - 1)` with maximum-match preference,
    unknown score `min_normal_score - 10`, deterministic first-path tie
    retention, and no control/byte/UNUSED pieces in the matching trie.
  - **BPE:** deterministic prefix-matching symbolization with longest
    user-defined symbol matches frozen, then SentencePiece's priority-queue
    merge agenda using piece scores and tie-breaking by lower left position
    (higher score first). Merges may use normal/user-defined/UNUSED pieces and
    skip reserved types; deterministic encoding corresponds to dropout
    `alpha = 0`. UNUSED merged pieces are recursively resegmented through the
    recorded merge tree when needed.
  - **WORD:** splits the normalized text into `▁`-prefixed words using
    SentencePiece `SplitIntoWords` defaults and maps each word through
    normal/user-defined pieces; missing, UNUSED, and reserved words map to the
    unknown ID, preserving consecutive unknown-run merging.
  - **CHAR:** walks UTF-8 characters while preferring longest user-defined
    multi-character matches, then maps each symbol through normal/user-defined
    pieces (missing/UNUSED/reserved map to unknown).
- **Unknown and byte fallback.** Without byte fallback, consecutive unknown
  characters merge into one unknown ID for `encode` and into a single raw-surface
  token for `tokenize`. With `byte_fallback = true`, unknown UTF-8 bytes emit
  `<0x00>`..`<0xFF>` BYTE pieces; decoding queues consecutive BYTE pieces,
  decodes valid UTF-8, and replaces invalid bytes individually with U+FFFD.
- **Special tokens and decoding.** Control pieces are skipped during decoding;
  unknown IDs decode to the model's `unk_surface` unless
  `decode(ids, { skip_special_tokens = true })` is requested. Decoding strips a
  single leading `▁` at the start according to SentencePiece's dummy-prefix and
  whitespace-removal rules, replaces remaining `▁` with spaces, handles
  `treat_whitespace_as_suffix`, and exposes `unk_id()`, `bos_id()`, `eos_id()`,
  and `pad_id()` (one-based IDs or `nil`).
- **Encoding options.** `encode(text, options)` accepts `add_special_tokens`
  (default `true`), per-call `add_bos`/`add_eos` booleans overriding configured
  wrappers, `max_length`, `truncation`, `unk_piece`, and `reverse` (same
  wrapper-preserving truncation contract as the other tokenizers).
  `tokenize(text, options)` returns piece strings (merged raw surfaces for
  unknown runs and `<0xXX>` pieces for byte fallback) without wrapper tokens;
  with `{ unk_piece = true }` (also accepted by `encode`, where IDs are
  unchanged), each contiguous unknown run emits the model's configured
  `unk_piece` string once instead of the raw surface, matching SentencePiece's
  `unk_piece` extra encode option. Byte-fallback models still emit `<0xXX>`
  byte pieces for unknown bytes. With `reverse = true`, `encode` reverses the
  encoded content IDs before optional BOS/EOS wrappers and before
  `max_length` truncation; `tokenize(text, { reverse = true })` reverses piece
  strings (and composes with `unk_piece`). Tokenization-only `unk_piece` and
  `reverse` are rejected in structured `encode_batch` options. `encode_batch`/`decode_batch` loop the
  single-item methods; structured padded/tensor batch output is available for
  BPE/WordPiece/SentencePiece through the shared batch encoder.
- **Inspection methods.** `piece_score(id)`, `is_normal(id)`, `is_unknown(id)`,
  `is_control(id)`, `is_user_defined(id)`, `is_byte(id)`, `is_unused(id)`,
  `token_to_id`, `id_to_token`, `convert_tokens_to_ids` (unknown tokens fall
  back to the unknown ID), `convert_ids_to_tokens`, `vocab_size`, `get_vocab`,
  and `state_dict`/`load_state_dict`.

Fixtures generated by executing **SentencePiece 0.2.3** cover identity
normalization, byte fallback, `nmt_nfkc` precompiled charsmap normalization with
user-defined/control pieces and custom `unk_surface`,
`treat_whitespace_as_suffix`, and dedicated BPE (with user-defined symbols and
byte fallback), WORD (with user-defined symbol and unknown-run merging), and
CHAR (with multi-character user-defined symbols) models; expected piece tables,
scores, types, IDs, pieces, decoded text, normalized text, and BOS/EOS wrappers
all match the reference.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.load_sentencepiece("/path/to/tokenizer.model")
local ids = tokenizer:encode("Hello world", { add_bos = true, add_eos = true })
local text = tokenizer:decode(ids, { skip_special_tokens = true })
local normalized = tokenizer:normalize("  Hello   world  ")
```

Remaining SentencePiece scope is explicit: model **training** (EM/Unigram/
BPE/WordPiece SentencePiece trainers), BPE dropout/`SampleEncode` and n-best
APIs, non-empty denormalizer charsmap specs, and normalized-to-original
alignment/offsets are not implemented. Structured
batch encoding is supported for SentencePiece through the shared batch helper;
SentencePiece `encode_batch` still requires explicit `pad_token_id` when the
model has no `<pad>` control piece. `from_pretrained` now detects SentencePiece
model directories as described below; model files can also be loaded directly
with `load_sentencepiece`.

## Load tokenizer files

`sm.tokenizer.load_bpe(vocab_path, merges_path, options)` loads a GPT-2 style
`vocab.json` JSON object mapping tokens to dense zero-based integer IDs and a
`merges.txt` file. File IDs are converted to Snowmoon's dense **one-based** IDs.
The merges file accepts LF or CRLF line endings, optional leading UTF-8 BOM, and
skips lines beginning with `#version`. Every other line must contain exactly two
non-empty token strings separated by one ASCII space; both tokens and their
concatenation must exist in the vocabulary, and duplicate merge pairs are
rejected. `options` accepts the `BPE` options except `vocab` and `merges`.

`sm.tokenizer.load_wordpiece(vocab_path, options)` loads a BERT-style
`vocab.txt`, one token per line. Trailing ASCII whitespace is trimmed and LF,
CRLF, and an optional leading UTF-8 BOM are accepted; line order defines the
dense zero-based file IDs, converted to one-based Snowmoon IDs. Empty lines,
empty files, and duplicate tokens are rejected. `options` accepts the
`WordPiece` options except `vocab`.

`sm.tokenizer.from_pretrained(directory, options)` loads a local directory
containing classic or SentencePiece tokenizer files. `options` accepts
`{ kind = "bpe" }`, `{ kind = "wordpiece" }`, or `{ kind = "sentencepiece" }`
to resolve a directory containing multiple layouts; omit `kind` for automatic
detection. A BPE layout uses `vocab.json` and `merges.txt`; a WordPiece layout
uses `vocab.txt`; a SentencePiece layout uses one recognized model file:
`tokenizer.model`, `spiece.model`, `sentencepiece.bpe.model`, `spm.model`, or
`vocabulary.spm` (the KerasHub asset name). Mixing layouts without `kind`, or
providing multiple SentencePiece model files, raises an ambiguity error. A
directory containing only `tokenizer.json` remains an explicit unsupported
error; when a recognized model/classic layout is present, `tokenizer.json` is
ignored and Snowmoon loads the native files. SentencePiece model files can
also be loaded directly with `sm.tokenizer.load_sentencepiece`.

The directory loader also reads these optional files when present:

- `tokenizer_config.json`: supported BPE behavior keys are `byte_level`,
  `lowercase`, `add_prefix_space`, `add_bos_token`, and `add_eos_token`;
  supported WordPiece behavior keys are `do_lower_case`, `strip_accents`
  (`null` selects the automatic default), `tokenize_chinese_chars`,
  `never_split`, and `max_input_chars_per_word`. Supported special-token keys
  are `unk_token`, `sep_token`, `pad_token`, `cls_token`, `mask_token`,
  `bos_token`, `eos_token`, `additional_special_tokens`,
  `extra_special_tokens`, and `added_tokens_decoder`. `do_basic_tokenize` may
  only be `true`; `errors` may only be `"replace"`. Common HuggingFace metadata
  keys (`model_max_length`, `tokenizer_class`, `name_or_path`, `auto_map`,
  `chat_template`, `clean_up_tokenization_spaces`, backend/padding/truncation
  metadata, and legacy file-path metadata) are ignored. Unknown configuration
  keys are rejected. For BPE, a non-null `pad_token` is treated as an additional
  special atomic token; it has no BPE `pad_token` property.
- `special_tokens_map.json`: stores the same named and additional special-token
  keys as strings, AddedToken objects, or arrays (for additional tokens). If
  both configuration files define the same named role or special token
  differently, loading fails instead of guessing precedence.
- `added_tokens.json` and/or `tokenizer_config.json`'s
  `added_tokens_decoder`. The decoder keys are zero-based decimal ID strings
  without leading zeros and values are token strings or AddedToken objects with
  `content`, `special`, `normalized`, `lstrip`, `rstrip`, and `single_word`
  (optional `__type = "AddedToken"`). Legacy `added_tokens.json` maps token
  strings to zero-based IDs. If both files mention a token, their IDs must agree.
  Tokens already in the base vocabulary must declare their matching base file
  ID; new tokens must occupy consecutive IDs beginning at the base vocabulary
  size. Named and additional special tokens named in configuration are always
  marked special. Missing named/additional special tokens not already in the
  declared added-token list are appended deterministically after declared extras:
  named roles in tokenizer order (BPE: unk, bos, eos, pad, sep, cls, mask;
  WordPiece: unk, sep, pad, cls, mask, bos, eos), then
  `additional_special_tokens` followed by `extra_special_tokens`, removing
  duplicates by first occurrence.

SentencePiece directory loading (`from_pretrained` with automatic detection
or `kind = "sentencepiece"`) follows HuggingFace Llama/T5 file conventions plus
Snowmoon/KerasHub-compatible asset names. The SentencePiece model itself
supplies pieces, scores, types, normalizer rules, and default special tokens.
Optional `tokenizer_config.json` / `special_tokens_map.json` may set
`add_bos_token` and `add_eos_token` booleans (default `false`, matching
`load_sentencepiece`, not HF Llama's hardcoded default `true`); behavior keys
other than these two are rejected. Named token roles (`unk_token`, `sep_token`,
`pad_token`, `cls_token`, `mask_token`, `bos_token`, `eos_token`) must match the
model's role token when that role exists or name a token already present in the
model vocabulary; disabling a model role with `null` is rejected; additional
special tokens must already exist in the model vocabulary.
`added_tokens_decoder` and legacy `added_tokens.json` entries are validated
against existing model IDs (zero-based file IDs) and must match the model
pieces; Snowmoon does not dynamically add tokens to a SentencePiece model.
`legacy` and `use_default_system_prompt` must be booleans when present and are
accepted as ignored HF metadata; `sp_model_kwargs` must be absent, `null`, or an
empty object, and `extra_ids` must be absent, `null`, or `0`. Unknown config
keys, conflicting role definitions between the two config files, non-matching
added-token IDs, non-empty `sp_model_kwargs`, and `extra_ids > 0` fail clearly.
HF Transformers v4.30/v5 Llama uses `tokenizer.model` and T5 uses
`spiece.model`; KerasHub SentencePiece tokenizers save `vocabulary.spm` with
`add_bos`/`add_eos` defaults false. SentencePiece directory loading does not
parse `tokenizer.json` pipelines or support runtime added tokens.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.from_pretrained("/path/to/local/tokenizer")
local ids = tokenizer:encode("Hello, world!")
local text = tokenizer:decode(ids, { skip_special_tokens = true })
```

SentencePiece model loading, encoding, normalization, decoding, structured
batch encoding, and automatic directory loading in `from_pretrained` are
supported for existing UNIGRAM, BPE, WORD, and CHAR `.model` files;
SentencePiece model training, BPE dropout/n-best sampling, and denormalizer
charsmaps are not bundled. `tokenizer.json` pipelines, TF-Text threshold-style
WordPiece learner options, and remote hub downloads are not bundled. Supply vocabulary/merges/vocab.txt/`.model` files or a saved state
table, or train a BPE/WordPiece tokenizer with `train_bpe`/`train_wordpiece`.
All tokenizers are eager Lua host helpers and do not create device tensors
except through explicit structured batch encoding options.
