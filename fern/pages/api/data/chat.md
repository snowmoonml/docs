---
title: "sm.data.chat"
---

```lua
sm.data.chat.validate(messages, options)
sm.data.chat.render(messages, options)
sm.data.chat.encode(messages, options)
sm.data.chat.encode_batch(conversations, options)
```

`sm.data.chat` provides a strict, deterministic ChatML-style conversation
contract for SFT data validation and assistant-token loss masking. It is not a
general Jinja chat-template engine: the supported contract is a small subset
with explicit structure validation and segment-wise tokenization.

## Message validation

`sm.data.chat.validate(messages, options)` requires a nonempty dense array of
plain message tables with only `role` and `content` fields. Allowed roles are
`"system"`, `"user"`, and `"assistant"`. Content must be a string containing at
least one non-whitespace character, so an accidentally empty or missing system
instruction fails instead of silently disappearing. The function returns a
copied normalized message array.

Structural rules:

- a conversation starts with an optional `system` message followed by at least
  one `user` message;
- `system` is allowed only once and only first;
- after the optional system turn, roles must alternate `user`, `assistant`,
  `user`, `assistant`, ...;
- `options.require_system = true` requires a leading system turn;
- `options.require_assistant = true` requires at least one assistant turn.

Unknown options, unknown message fields, invalid roles, empty/blank content,
misordered systems, invalid starts (for example an assistant-first
conversation), and repeated same-role turns are rejected.

## Rendering

`sm.data.chat.render(messages, options)` validates first, then renders the
ChatML-style text:

```
<|im_start|>ROLE\nCONTENT<|im_end|>\n
```

for each message. With `options.add_generation_prompt = true`, the conversation
must end with a `user` message and the rendered string appends
`<|im_start|>assistant\n`. `options.template` accepts string overrides for
`im_start` (default `"<|im_start|>"`), `im_end` (default `"<|im_end|>"`), and
`newline` (default `"\n"`); non-string template markers are rejected for
rendering.

## Encoding and assistant-token loss masking

`sm.data.chat.encode(messages, options)` validates the conversation and
returns int64 tensors plus counts:

```lua
sm.data.chat.encode(messages, {
  tokenizer = tokenizer, -- must implement encode(text, { add_special_tokens = false })
  template = { im_start = 1, im_end = 2, newline = 3 }, -- strings or positive token IDs
  add_generation_prompt = false,
  require_system = false,
  require_assistant = true,
  device = "cpu",              -- "cpu" or "cuda"
  ignore_index = -100,         -- exact signed integer
})
```

The result is a table:

- `input_ids`: `{length}` int64 token tensor;
- `assistant_masks`: `{length}` int64 tensor with `1` on tokens belonging to
  assistant turns and `0` elsewhere;
- `labels`: `{length}` int64 tensor where assistant-mask tokens carry the token
  ID and all other positions carry `ignore_index`;
- `token_count`, `supervised_tokens`, `ignored_tokens`, `ignore_index`, and
  `add_generation_prompt`.

Encoding is deliberately segment-wise: each role/content/message segment is
encoded separately with `tokenizer:encode(text, { add_special_tokens = false })`,
template markers are resolved once (a string marker is encoded with the same
no-special-token rule, or a positive token ID can be given directly), and
concatenated in template order. Every segment must tokenize to at least one
token; empty segment tokenization fails rather than silently shifting masks.
This explicit contract avoids ambiguous cross-boundary merge behavior between
markers and message text. The default string markers require a tokenizer that
recognizes them; passing explicit special token IDs is the portable option.

For the ChatML template, the assistant message block includes the assistant
header, content, `<|im_end|>` marker, and trailing newline, matching the
Playbook/Transformers `{% generation %}...{% endgeneration %}` wrapper around
the whole assistant message. `add_generation_prompt` appends the assistant
header with mask `0` (not part of the loss).

`labels` follow HuggingFace/TRL causal-LM convention: labels align with
`input_ids` positions and non-assistant positions are `ignore_index`. For
Snowmoon's next-token loss, pass `logits[..., 1:T-1, :]` against
`labels[..., 2:T]`, for example:

```lua
local logits = model(input_ids) -- {batch, time, vocab}
local loss = sm.nn.cross_entropy(
  logits:slice(2, 1, time - 1):contiguous():reshape({ batch * (time - 1), vocab }),
  labels:slice(2, 2, time):contiguous():reshape({ batch * (time - 1) }),
  { ignore_index = -100 })
```

Changes to logits at ignored target positions must not affect the loss; this
is covered by tests and fixture reference checks.

## Batched chat encoding

`sm.data.chat.encode_batch(conversations, options)` accepts a nonempty dense
array of conversations and forwards the same `tokenizer`/`template`/
validation/`device`/`ignore_index` options as `encode`, plus `max_length`
(positive exact integer), `truncation_side` (`"right"` default or `"left"`),
and `pad_token_id` (non-negative exact integer, default `0`). It encodes every
conversation with the single-conversation contract, optionally truncates
`input_ids`/`assistant_masks`/`labels` from the requested side, and right-pads
all rows to the longest effective length. It returns int64 tensors
`{batch, width}` for `input_ids`, `assistant_masks`, `attention_mask`, and
`labels` (padding uses `pad_token_id`, mask `0`, and label `ignore_index`),
plus `lengths` `{batch}`, `batch_size`, `width`, `token_count`,
`supervised_tokens`, `padding_tokens`, `ignore_index`, `add_generation_prompt`,
and `pad_token_id`.

## Scope

The module intentionally validates formatting and constructs deterministic
token/mask/label contracts; it does not implement arbitrary Jinja templates,
tool-call grammar, or model-specific eos handling beyond the explicit
template markers and `add_generation_prompt`.
