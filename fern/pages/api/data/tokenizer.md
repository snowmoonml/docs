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
sm.tokenizer.train_sentencepiece(texts, options)
sm.tokenizer.SentencePiece(state)
sm.tokenizer.from_pretrained(directory, options)
```

Tokenizers operate on Lua strings and return Snowmoon token IDs as **one-based**
integers, matching `sm.nn.Embedding`, `cross_entropy`, and the rest of the
engine. Vocabulary IDs are also one-based: pass a dense array of token strings
or a table mapping each token string to a dense one-based integer ID. BPE and
WordPiece expose `encode`, `encode_batch`, `decode`, `decode_batch`,
`tokenize_batch`,
(`batch_decode` is an alias of `decode_batch` on BPE, WordPiece, and
SentencePiece),
`tokenize`, `normalize`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `token_to_id`,
`id_to_token`, `vocab_size`, `get_vocab`, `state_dict`,
`prepare_load_state_dict`, and `load_state_dict`. `decode`, `decode_batch`, and
`convert_ids_to_tokens` accept dense Lua ID arrays as well as 1D/2D `int32` or
`int64` tensors. `encode_batch` for BPE, WordPiece, and SentencePiece supports both the legacy
array-of-ID-arrays return and structured batch encoding with padding,
truncation, attention masks, token-type IDs, and tensors on a selected device
(see **Batch encoding** below). SentencePiece models also expose
SentencePiece-specific piece score, type, special-ID, normalization, and
serialization methods (`serialized_model_proto()`, `save_model(path, options)`,
`save_vocab(path, options)`) described below. `state_dict` tables work with
`sm.checkpoint.save`/`load`, and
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
| `unk_token` / `bos_token` / `eos_token` | `"<\|endoftext\|>"` | Named tokens resolved against the vocabulary. Missing tokens are only allowed when not required by the options. `false` disables a named token. |
| `special_tokens` | `{}` | Token strings appended to the vocabulary if missing and treated as atomic raw special tokens during encode/decode. |
| `added_tokens` | `{}` | Added-token strings or `{ content = ..., special = ..., normalized = ..., lstrip = ..., rstrip = ..., single_word = ... }` tables appended if missing and matched atomically. See **Added tokens** below. |

Byte-level BPE mirrors GPT-2's pre-tokenization: contractions (`'s`, `'t`,
`'re`, `'ve`, `'m`, `'ll`, `'d`), runs of letters, numbers, or other
non-whitespace characters with an optional leading ASCII space, and whitespace
runs are split before BPE merges, so merges never cross pre-token boundaries.
`normalize(text)` returns the tokenizer's raw normalizer view: BPE applies
configured substring lowercasing (or returns text unchanged); WordPiece applies
BERT cleanup, whitespace-to-space mapping, optional lowercasing/accent
stripping, and CJK spacing, without matching special tokens or applying
pre-tokenization. `tokenize` returns token strings; `encode` maps them to IDs
and validates `max_length`/`truncation` options (`add_special_tokens`, `max_length`,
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
  `return_attention_mask`, `return_token_type_ids`, `return_tensors`,
  `device`, `dtype`, `return_lengths`, `return_special_tokens_mask`,
  `return_overflowing_tokens`, or `stride`), it
  returns a table `{ input_ids = ..., attention_mask = ..., token_type_ids = ... }`. Fields disabled by options are omitted. Pass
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
| `dtype` | `"int64"` | `"int64"` or `"int32"`; only valid with `return_tensors = "tensor"` and applies to every returned ID/mask/type tensor. |
| `return_lengths` | `false` | Adds `lengths` (one unpadded truncated length per row; dense table in Lua mode, 1D tensor of `dtype` in tensor mode). |
| `return_special_tokens_mask` | `false` | Adds `special_tokens_mask` marking configured wrapper prefix/suffix special tokens as `1` and content/padding as `0`. |
| `return_overflowing_tokens` | `false` | Requires `truncation` and `max_length`. Splits each sample's content into overlapping windows of `max_length` (including wrapper specials), appends one row per window, and adds `overflow_to_sample_mapping` (one-based source row per window; dense Lua table or 1D tensor of `dtype` in tensor mode). |
| `stride` | `0` | Non-negative exact integer smaller than the available content length; requires `return_overflowing_tokens`. Successive windows advance by `content_limit - stride` content tokens. |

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
- Overflowing windows follow Snowmoon's deterministic left-to-right chunking
  (`content_limit = max_length - prefix - suffix`, advance by
  `content_limit - stride`) with one-based `overflow_to_sample_mapping` values;
  `truncation_side` is not applied to overflowing chunks. Sentence-pair
  encoding, offsets, `return_length` (singular), and tokenizer-level dynamic
  padding state are not bundled.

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
  `treat_whitespace_as_suffix`, special piece names, `unk_surface`),
  `NormalizerSpec` fields (name, precompiled charsmap, `add_dummy_prefix`,
  `remove_extra_whitespaces`, `escape_whitespaces`), and optional
  `DenormalizerSpec` fields with a precompiled charsmap. Malformed protobufs,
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
  and `pad_id()` (one-based IDs or `nil`). When the model contains a
  `DenormalizerSpec` with a non-empty precompiled charsmap (for example from
  SentencePiece `denormalization_rule_tsv`), decoding applies that denormalizer
  Normalizer to the final detokenized text with no dummy-prefix/whitespace
  escaping and no user-defined prefix protection, matching SentencePiece
  `DecodeOptimized`; state dictionaries/checkpoints preserve and validate the
  denormalizer spec.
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
- **Token offsets.** `encode_with_offsets(text, options)` returns
  `{ ids = {...}, tokens = {...}, offsets = {...}, normalized = normalized_text }`
  with one `{ begin_offset, end_offset }` entry per token in original-input
  **character** coordinates (0-based UTF-8 codepoint indices, matching
  SentencePiece Python `encode_as_offset_mapping`). Normalization alignment
  follows SentencePiece `Normalizer::Normalize` `norm_to_orig` semantics
  (dummy-prefix and whitespace tokens can have zero-width spans), unknown runs
  merge their spans, and byte-fallback tokens use zero-width leading-byte spans
  with the full original span on the final byte. `options` accepts the encode
  options (`add_special_tokens`, `add_bos`, `add_eos`, `unk_piece`, `reverse`,
  `max_length`, `truncation`); BOS offsets are `(0, 0)` and EOS offsets are
  `(char_count, char_count)`, and reversal/truncation keep offsets aligned with
  IDs/tokens. Structured `encode_batch` does not provide offsets. Fixtures in
  `tests/fixtures/sentencepiece_offsets.lua` are generated by executing
  SentencePiece 0.2.3 `encode_as_offset_mapping` across UNIGRAM/BPE/WORD/CHAR
  models and normalization/byte-fallback cases.
- **Unigram N-best decoding.** `nbest(text, options)` returns a dense array of
  alternative segmentations `{ ids = {...}, tokens = {...}, score = number }`
  ordered by descending SentencePiece path score. It is available only for
  UNIGRAM models; BPE/WORD/CHAR raise `NBestEncode is not available for the
  current model`, matching SentencePiece. `options` accepts `nbest_size`
  (default `1`, exact integer in `[1, 512]`), `add_special_tokens`, `add_bos`,
  `add_eos`, `unk_piece`, and `reverse` with the same wrapper/reverse/unknown
  token rules as `encode`; `max_length`/`truncation` are rejected for N-best.
  Results use the exact SentencePiece lattice/A* scoring over
  character positions (normal scores, user-defined `0.1 * (char_length - 1)`,
  unknown `min_score - 10`), shared unknown-run/byte-fallback postprocessing,
  and wrapper/reverse ordering. As in SentencePiece, `nbest_size = 1` and empty
  normalized input return score `0.0`; larger requests return raw path sums.
  Scores may differ from C++ only by floating-point accumulation tolerance.
  Python `NBestEncode` proto/IDs/pieces and `add_bos`/`add_eos`/`reverse`/
  `emit_unk_piece` options are covered by SentencePiece 0.2.3 fixtures.
- **Stochastic SampleEncode.** `sample_encode(text, options)` samples a
  segmentation and returns `{ ids = {...}, tokens = {...} }` using an explicit
  Snowmoon random source. `options` accepts `nbest_size` (default `-1`;
  exact integer `<= 512`; negative selects Unigram lattice sampling, `0`/`1`
  select deterministic Viterbi, values `> 1` sample from that many Unigram
  N-best paths; BPE accepts and ignores the value after validation),
  `alpha` (default `0.1`; non-negative finite float32: BPE dropout probability
  where `>= 1` drops every merge, or Unigram inverse temperature where `0`
  is uniform), `source` (a random key or generator required for stochastic
  branches and ignored without consumption by deterministic branches), and the
  same `add_special_tokens`, `add_bos`, `add_eos`, `unk_piece`, `reverse`,
  `max_length`, and `truncation` options as `encode` with the same
  reverse-before-wrapper/truncation and atomic validation ordering. BPE
  follows SentencePiece v0.2.3 `bpe_model.cc` BPE-dropout: longest user-defined
  symbols freeze initial symbols, merge candidates use score-descending/left-
  ascending priority queue order, each non-stale popped merge performs one
  Bernoulli draw and skips the merge on success, `alpha = 0` performs no draws,
  and `alpha >= 1` skips the merge loop while retaining UNUSED resegmentation
  mapping. Unigram negative `nbest_size` uses exact forward-filtering/
  backward-sampling over the populated lattice with one categorical draw per
  selected node including the final BOS step; `nbest_size > 1` performs one
  categorical draw over softmax(`alpha * score`) of the existing N-best paths
  (so empty input still consumes one draw for a singleton N-best list).
  WORD and CHAR raise `SampleEncode is not available for the current model`.
  Random keys are stateless and restart their local counter each call; mutable
  generators advance one Philox block per draw and support
  `state_dict`/`load_state_dict` resume. Validation failures do not consume the
  source. Sampling options are not accepted by `encode_batch`; sample each
  text explicitly. Snowmoon diverges from SentencePiece's process-global
  `absl::BitGen`/`SetRandomGeneratorSeed`, Python `Encode(enable_sampling=true)`
  convenience arguments, and Python's rejection of deterministic
  `nbest_size` 0/1 (Snowmoon follows the C++ direct SampleEncode branch), and
  from HuggingFace tokenizers' BPE dropout (its delayed retry list differs from
  SentencePiece's permanent skip and it uses unseeded global Rust RNG);
  TensorFlow Text's `SentencepieceTokenizer` likewise exposes `nbest_size`/
  `alpha` without an explicit seed. `tests/fixtures/sentencepiece_sampling.lua`
  contains 66 native SentencePiece 0.2.3 deterministic BPE/Unigram reference
  cases and 22 explicit-RNG stochastic cases generated by an independent Python
  reference implementing Snowmoon Philox draws, BPE dropout, Unigram lattice
  sampling, and real SentencePiece N-best protos; tests cover generator
  continuation/checkpoint resume, stateless keys, byte fallback, wrappers/
  reverse/truncation, atomic failures, and CPU/CUDA/Modal execution.
- **Unigram/BPE/WORD/CHAR training.** `sm.tokenizer.train_sentencepiece(texts,
  options)` trains and returns a ready-to-use SentencePiece tokenizer from an
  array or iterator of strings (see **SentencePiece training** below). Unigram
  mirrors SentencePiece v0.2.3 suffix-array seed extraction, discrete-pruning
  EM with Digamma M-step, N-best alternative-loss pruning, and unreachable
  Viterbi-shadow pruning; BPE mirrors standard required-character merge
  training; WORD and CHAR learn frequency-scored words/characters. All four
  support required characters, byte fallback, control/user-defined symbols,
  and custom special IDs. Non-identity normalization, automatic character
  coverage/sparse global-search pruning, seed-piece files, and protobuf
  `.model`/`.vocab` serialization via `serialized_model_proto()`,
  `save_model`, `save_vocab`, and training `model_prefix`, plus custom
  SentencePiece normalization charsmap compilation from
  `normalization_rule_tsv`, are implemented.
- **Inspection methods.** `piece_score(id)`, `is_normal(id)`, `is_unknown(id)`,
  `is_control(id)`, `is_user_defined(id)`, `is_byte(id)`, `is_unused(id)`,
  `token_to_id`, `id_to_token`, `convert_tokens_to_ids` (unknown tokens fall
  back to the unknown ID), `convert_ids_to_tokens`, `vocab_size`, `get_vocab`,
  and `state_dict`/`load_state_dict`.

Fixtures generated by executing **SentencePiece 0.2.3** cover identity
normalization, byte fallback, `nmt_nfkc` precompiled charsmap normalization with
user-defined/control pieces and custom `unk_surface`,
`treat_whitespace_as_suffix`, dedicated BPE (with user-defined symbols and
byte fallback), WORD (with user-defined symbol and unknown-run merging), CHAR
(with multi-character user-defined symbols), and a model trained with
`denormalization_rule_tsv` (denormalizer charsmap mapping `a->A`, `o->O`,
space `->_`, `ll->LL`); expected piece tables, scores, types, IDs, pieces,
decoded text, normalized text, and BOS/EOS wrappers all match the reference.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.load_sentencepiece("/path/to/tokenizer.model")
local ids = tokenizer:encode("Hello world", { add_bos = true, add_eos = true })
local text = tokenizer:decode(ids, { skip_special_tokens = true })
local normalized = tokenizer:normalize("  Hello   world  ")
```

### SentencePiece training

`sm.tokenizer.train_sentencepiece(texts, options)` mirrors the identity
normalizer subset of SentencePiece v0.2.3 `TrainerInterface` and the BPE, WORD,
and CHAR trainers. `texts` is a nonempty dense array of strings or a Lua
iterator returning strings until `nil`. Options are strictly validated;

| Option | Default | Behavior |
| --- | --- | --- |
| `model_type` | `"unigram"` | `"unigram"`, `"bpe"`, `"word"`, or `"char"`. |
| `vocab_size` | Required | Positive exact integer; includes meta pieces. |
| `character_coverage` | `0.9995` | Float in `[0.98, 1]`; characters not covered are replaced by U+2585 during corpus training (ignored in BPE `auto_character_coverage` mode). |
| `auto_character_coverage` | `false` | BPE and Unigram: requires `byte_fallback = true` and empty `required_chars`; performs no fixed required-character replacement. BPE runs standard merge discovery up to the full normal-piece budget, then applies SentencePiece's Fenwick-tree global-search pruning over subword prefix/constituent-character/standalone multibyte-character gains. Unigram runs SentencePiece 0.2.3's sparse primal-dual L1 pruning and post-Lasso debiased refit (Snowmoon auto-enables the experimental `use_sparse_pruning` path for Unigram auto mode). WORD/CHAR are rejected. |
| `hard_vocab_limit` | `true` | BPE/WORD fail if the requested vocabulary cannot be reached; CHAR always and WORD with `use_all_vocab`/`hard_vocab_limit=false` trim to actual pieces. |
| `use_all_vocab` | `false` | WORD/CHAR only; include all observed words/characters regardless of `vocab_size`. |
| `seed_sentencepiece_size` | `1000000` | Unigram seed candidate cap; `0` selects `max(100000, vocab_size * 8)`. |
| `shrinking_factor` | `0.75` | Unigram pruning factor in `[0.5, 0.95]`. |
| `num_sub_iterations` | `2` | Unigram EM sub-iterations per pruning round in `[1, 10]`. |
| `num_threads` | `16` | Exact integer in `[1, 1024]`; reproduces SentencePiece's worker partition and float accumulation order for Unigram EM counts. |
| `max_sentencepiece_length` | `16` | Exact integer in `[1, 512]`; BPE/Unigram piece codepoint limit. |
| `max_sentence_length` | `4192` | Exact integer in `[10, 1073741824]`; longer input lines are skipped. |
| `split_by_whitespace` | `true` | BPE splits normalized text into whitespace words before merging. |
| `split_by_unicode_script` | `true` | BPE forbids pieces spanning different Unicode scripts using SentencePiece's generated script table (Hiragana/Katakana are merged into Han). |
| `split_by_number` / `split_digits` | `true` / `false` | BPE number-boundary and single-digit piece rules. |
| `treat_whitespace_as_suffix` | `false` | Normalize dummy-prefix whitespace as a suffix. |
| `allow_whitespace_only_pieces` | `false` | Allow multi-whitespace pieces in BPE piece validation. |
| `normalization_rule_name` | `"identity"` | Supports `"identity"`, built-in `"nmt_nfkc"` / `"nmt_nfkc_cf"` (bundled SentencePiece v0.2.3 precompiled charsmap blobs, lazily decoded), and `"user_defined"` (requires `normalization_rule_tsv`, which forces the model name to `"user_defined"` like SentencePiece). |
| `normalization_rule_tsv` | `""` | Path to a SentencePiece-compatible normalization TSV (`hex codepoints<TAB>hex codepoints`, optional `U+` prefix, optional empty target deletion, extra fields ignored, duplicate sources last-wins). Compiles to a Darts-clone precompiled charsmap blob compatible with SentencePiece. |
| `add_dummy_prefix` / `remove_extra_whitespaces` | `true` / `true` | Identity-normalizer whitespace options (same as `load_sentencepiece`). |
| `escape_whitespaces` | `true` | Must be `true`, matching SentencePiece trainer validation. |
| `unk_id` / `bos_id` / `eos_id` / `pad_id` | `0` / `1` / `2` / `-1` | Meta piece IDs (`-1` disables); IDs must fit `vocab_size` and be unique. |
| `unk_piece` / `bos_piece` / `eos_piece` / `pad_piece` | `<unk>`, `<s>`, `</s>`, `<pad>` | Non-empty UTF-8 meta strings. |
| `unk_surface` | `" ⁇ "` | Decode replacement surface for unknown pieces. |
| `control_symbols` / `user_defined_symbols` | `{}` | Dense arrays of unique UTF-8 strings; WORD training also adds `▁`-prefixed user-defined symbols like SentencePiece. |
| `required_chars` | `""` | UTF-8 characters forced into the character set; always sorted ahead during coverage selection. |
| `byte_fallback` | `false` | Adds all 256 `<0x00>`..`<0xFF>` byte meta pieces; allows `unk_id = -1`. |
| `add_bos_token` / `add_eos_token` | `false` | Snowmoon tokenizer wrapper flags stored in state (not SentencePiece trainer flags). |
| `input_format` | `"text"` | `"text"` treats corpus entries as raw sentences; `"tsv"` parses each entry as `word<TAB>positive_integer_freq` and uses that frequency as the sentence weight (blank/malformed lines and non-positive/non-integer frequencies fail strictly; empty words are skipped). |
| `seed_sentencepieces_file` | `""` | Unigram only: path to `piece<TAB>positive_integer_freq` lines. Valid unseen pieces are added to all-character seeds with raw score `freq * codepoint_length` (last frequency does not override earlier duplicates; duplicate/invalid/single-character pieces are skipped, seeded order sorted by score/piece), then converted to log probabilities. |
| `pretokenization_delimiter` | `""` | Unigram/BPE only: literal delimiter replaced with SentencePiece's pretokenization boundary before character coverage/merging, preventing pieces from crossing it. |
| `model_prefix` | Unset | When given, writes `<prefix>.model` and `<prefix>.vocab` atomically (replacing existing files, matching SentencePiece trainer behavior) and still returns the tokenizer. |
| `vocabulary_output_piece_score` | `true` | Whether `model_prefix` and `save_vocab` include `piece\tscore` columns or plain piece lines. |

Preprocessing follows SentencePiece `TrainerInterface::LoadSentences`: corpus
lines are normalized with the identity normalizer, meta piece occurrences are
replaced with U+001F, rare characters are replaced with U+2585, and required
character coverage is calculated by sorting required characters first, then
frequency descending, then codepoint. Unigram seeds all observed covered
characters plus maximal repeated substrings extracted from suffix-array LCP
intervals (length/UTF-8 boundary/script/whitespace validation, frequency >= 2,
`freq * codepoint_length` ordering, log-probability normalization), processed in
500 MB corpus chunks with per-sentence NUL boundaries and aggregate score-based
GC across chunks (matching SentencePiece v0.2.3 `MakeSeedSentencePiecesFromCorpus`),
then runs SentencePiece's E-step lattice marginals (float accumulation
partitioned across `num_threads` workers and merged in worker order), Bayesian
Digamma M-step with expected-frequency threshold `0.5`, N-best second-path loss
pruning with `shrinking_factor`/`desired_vocab = floor(vocab_size * 1.1)`,
unreachable Viterbi-shadow pruning, and required-character finalization with
`min_score + 0.0001 * index` penalties. When `auto_character_coverage` is enabled
for Unigram, the same Unigram seed extraction is followed by SentencePiece
v0.2.3's sparse primal-dual L1 trainer (dynamic 0.75 quantile shadow-price
annealing, soft-threshold proximal M-step with 50-epoch cap, and post-Lasso
debiased MLE refit) and finalization without synthetic required-character
penalties. BPE keeps required characters as the
base alphabet and performs SentencePiece's merge-frequency loop with occurrence
position bookkeeping, incremental frequency resets, piece validity checks, and
priority ordering (frequency descending, shorter codepoint length, then piece
bytes). WORD counts default `SplitIntoWords` words by frequency; CHAR emits
covered characters. WORD/CHAR scores use `log(f32(count)) - log(f32(total))`;
BPE merge/required-character scores are `-index`. Meta pieces occupy their
configured IDs (control/user/byte pieces fill lowest free IDs) and normal pieces
fill the remaining IDs in final order, matching `TrainerInterface::Serialize`.
As in SentencePiece, the C++ trainer's flat-hash iteration order can affect
ties during BPE merge discovery; Snowmoon uses deterministic corpus/insertion
order and documents that tie divergence; all committed fixtures are tie-free and
match exactly. Unigram EM float operations emulate C++ float32 and worker-order
merging, matching native trained scores/order exactly on the fixtures.

`tests/fixtures/sentencepiece_training.lua` contains 21 models generated by
executing SentencePiece 0.2.3 on tiny corpora with `normalization_rule_name =
"identity"`, covering BPE (default, soft limit, split-by-whitespace off,
whitespace suffix, script/number/digit splits, coverage trimming, custom IDs,
control/user-defined symbols, byte fallback, required chars), WORD (default,
all-vocab, specials, coverage, suffix), and CHAR (default, all-vocab, suffix,
specials). `tests/fixtures/sentencepiece_custom_normalizer.lua` contains 4 native
SentencePiece 0.2.3 models trained with a custom `normalization_rule_tsv`
(multi-codepoint mappings, deletion, U+ prefix, comment field, LF rule,
UTF-8/ligature targets) across BPE/Unigram/WORD/CHAR, with normalized text and
encode/decode probes. `tests/fixtures/sentencepiece_serialization.lua` adds 8 expected ModelProto
byte blobs generated with Python protobuf (handcrafted Unicode/custom states
plus binary charsmap `nfkc`/`bpe`/`bpe_byte` and denormalizer fixture models)
and 2 native SentencePiece 0.2.3 `.vocab` texts with and without scores.
`tests/fixtures/sentencepiece_unigram_training.lua` adds 17 native
Unigram EM models covering default/soft/hard limits, split-whitespace off,
seed-size cap, EM settings, max piece length, byte fallback, specials, required
characters, coverage, whitespace suffix, Unicode-script/number/digit splits,
custom IDs, whitespace-only pieces, and exact hard vocab limits. Piece
strings/types match exactly, scores match within `1e-5`, and plain encode
IDs/tokens and decode outputs match native SentencePiece; tests also cover
default `model_type="unigram"`, dynamic seed sizing, iterators, hard/soft vocab
limits, wrappers/custom special pieces, line filtering, unk_id=-1 byte
fallback, state/checkpoint round-trips, validation, and CPU/CUDA/Modal
execution. `SentencePiece:serialized_model_proto()` writes a protobuf
`ModelProto` using the Snowmoon-carried subset of pieces, `TrainerSpec`,
`NormalizerSpec`, and optional `DenormalizerSpec` fields; bytes match the
independent Python-protobuf fixtures exactly, and trained/loaded `.model` files
written by Snowmoon were verified to load in SentencePiece 0.2.3 with identical
pieces and decoded text (with Snowmoon's one-based IDs converted at the
boundary). `save_model(path, options)` and `save_vocab(path, options)` write
atomically, require a new path unless `overwrite = true`, and `save_vocab`
accepts `include_scores` (default `true`). `.vocab` uses SentencePiece's
tab-separated default `%.6g` float formatting including `-0`, or plain piece
lines when scores are disabled. Training with `model_prefix` writes both files
and returns the tokenizer. Custom normalization TSV compilation builds the same
precompiled charsmap structure (`<uint32 trie size><Darts XOR double array>
<null-terminated normalized targets>`) used by SentencePiece v0.2.3; one-pass
leftmost-longest replacement, deletions, multi-codepoint targets, and
target-offset strings match native normalization exactly on fixture probes. The
compiled charsmap and TSV path are stored in tokenizer state, serialized into
ModelProto `NormalizerSpec`, and written models load in native SentencePiece
0.2.3.

Unigram sparse `auto_character_coverage` pruning and large-corpus
chunked suffix-array seed extraction are implemented, along with
built-in `nmt_nfkc`/`nmt_nfkc_cf` normalization blobs, BPE
`auto_character_coverage` global-search pruning, custom `normalization_rule_tsv`
compilation, TSV weighted corpora, `seed_sentencepieces_file`, and
`pretokenization_delimiter`. `tests/fixtures/sentencepiece_unigram_auto_coverage.lua`
was generated by executing native SentencePiece 0.2.3 `spm_train` with
`--use_sparse_pruning=true --auto_character_coverage=true --byte_fallback=true`
for single-epoch and multi-epoch primal-dual sparse models; pieces, scores,
types, and encode/tokenize/decode probes match exactly. Chunked seed extraction
is verified through SentencePiece-faithful chunk-boundary tests and is consistent
with the single-chunk seed extraction on multi-chunk corpora.
Unigram, BPE, WORD, and CHAR training (identity normalizer), protobuf/vocab
serialization (`serialized_model_proto`, `save_model`, `save_vocab`,
`model_prefix`), N-best decoding, exact token offset mapping, denormalizer
charsmap decoding, and stochastic `sample_encode` (BPE dropout/Unigram
lattice/N-best with explicit RNG) are implemented. Structured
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
providing multiple SentencePiece model files, raises an ambiguity error.
When a recognized classic/SentencePiece layout is present, `tokenizer.json` is
ignored and Snowmoon loads the native files. A directory containing only
`tokenizer.json` loads the pipeline described by its `model.type`: byte-level
BPE (`model.type = "BPE"`) or BERT WordPiece (`model.type = "WordPiece"`).
Passing `kind = "bpe"` or `kind = "wordpiece"` with only `tokenizer.json` loads
the matching pipeline and rejects a different model type explicitly.
For BPE, the JSON loader supports dense zero-based `model.vocab`, string or
two-token-array `model.merges`, optional `added_tokens` with dense IDs,
`normalizer = null`, `Lowercase`, or `Sequence` wrappers, `ByteLevel`
pretokenizer/decoder with `use_regex = true`, and a `TemplateProcessing`
post-processor without special-token templates. For WordPiece, it supports
dense zero-based `model.vocab`, string/null `model.unk_token`,
`continuing_subword_prefix = "##"` (or absent/null), positive
`max_input_chars_per_word`, `normalizer = null`, `Lowercase`, `BertNormalizer`
(`clean_text = true`, `handle_chinese_chars`, `lowercase`, and
`strip_accents` with `null` meaning "follow `lowercase`"), or sequences of
those normalizers, `BertPreTokenizer`, a `WordPiece` decoder with prefix `##`
and `cleanup = true`, and a `TemplateProcessing` post-processor whose single
template is `[CLS] A [SEP]` and pair template is
`[CLS] A [SEP] B [SEP]` (with matching special-token IDs in `model.vocab`).
The same optional `tokenizer_config.json`, `special_tokens_map.json`, and
`added_tokens.json` roles/behavior files are honored and validated for both
pipelines. `model.type` values other than `"BPE"` and `"WordPiece"` (such as
`"Unigram"`), NFC or other unsupported normalizers, unsupported pre-tokenizers
or decoders, WordPiece prefixes other than `##`, nonstandard WordPiece
post-processor templates, BPE `post_processor` special-token templates,
`byte_fallback`, `fuse_unk`, BPE prefix/suffix fields, active BPE dropout,
configured JSON padding or truncation, and non-ByteLevel BPE tokenizers are
rejected with explicit errors. Apply padding and truncation when encoding.
Without an explicit unknown-token role, a null BPE `model.unk_token` disables
unknown-token substitution. SentencePiece
model files can also be loaded directly with
`sm.tokenizer.load_sentencepiece`.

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

SentencePiece model loading, encoding, normalization, decoding, stochastic
`sample_encode`, Unigram/BPE/WORD/CHAR training (identity or custom TSV
normalization), protobuf `.model` / `.vocab` serialization, structured batch
encoding, and automatic directory loading in `from_pretrained` are supported for existing
UNIGRAM, BPE, WORD, and CHAR `.model` files. Byte-level BPE and BERT
WordPiece `tokenizer.json` pipelines are supported as described above;
Unigram `tokenizer.json` pipelines, TF-Text threshold-style WordPiece learner
options, and remote hub downloads are not bundled. Supply
vocabulary/merges/vocab.txt/`.model` files or a saved state table, or train a
BPE/WordPiece tokenizer with `train_bpe`/`train_wordpiece`.
All tokenizers are eager Lua host helpers and do not create device tensors
except through explicit structured batch encoding options.
