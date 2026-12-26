---
title: "sm.nn.scaled_dot_product_attention"
---

```lua
sm.nn.scaled_dot_product_attention(query, key, value, options)
```

Computes attention over supplied query, key, and value tensors. The caller provides projected heads and can apply rotary embeddings before calling.

## Parameters

- `query` has shape `{batch, query_heads, query_time, depth}`.
- `key` has shape `{batch, kv_heads, key_time, depth}`.
- `value` has shape `{batch, kv_heads, key_time, value_depth}`.
- The inputs share a device and use a matching dtype of FP32, FP64, or BF16. The query head count must be divisible by the key/value head count. Each consecutive group of queries shares one key/value head.

| Option | Default | Behavior |
| --- | --- | --- |
| `causal` | `false` | Each query can see keys up to and including its position. |
| `query_offset` | `0` for equal causal lengths | Signed offset of the first query relative to the first key. Supply it explicitly when causal query and key lengths differ. |
| `attention_mask` | omitted | A tensor on the input device matching the input dtype (FP32 for BF16 inputs). Nonzero entries block a pair. |
| `bias` | omitted | A tensor on the input device matching the input dtype (FP32 for BF16 inputs). Values are added to the scaled scores. Negative infinity blocks a pair. |
| `scale` | `1 / sqrt(depth)` | Finite multiplier applied to the scores before the bias. |
| `dropout` | `0` | Dropout probability on the attention weights. |
| `seed` | omitted | Unsigned 32-bit integer. Required when dropout is positive. |
| `window_size` | omitted | Positive exact integer enabling a causal sliding window. A query at position `q` sees keys up to `q` and no older than `q - window_size + 1`, so the window includes the query itself. Requires `causal = true` (or a causal KV-cache call). |
| `sink_tokens` | `0` | Non-negative exact integer requiring `window_size`: the first `sink_tokens` absolute key positions stay visible in addition to the sliding window, subject to causality. |

Both score operands accept `{query_time, key_time}`, `{batch, query_time, key_time}`, or `{batch, query_heads, query_time, key_time}`. Each dimension can be size 1 for broadcasting. The causal rule, sliding window/sink overlay, the attention mask, and negative-infinity bias can each block a pair; all restrictions intersect.

With a dense KV cache, `window_size` and `sink_tokens` are evaluated against the full retained prefix positions. A compact `KVCache` created with `window_size`/`sink_tokens` retention must receive matching or smaller attention scope options; it stores only retained positions for future calls while each current append still uses the complete needed prefix for the appended chunk. Cached chunks and uncached attention return the same output, including gradients for uncached attention.

For the causal rule, key index `k` is visible to query index `q` if `k <= q + query_offset`. The indices in this rule are one-based. The offset is a displacement. Pass `0` for top-left alignment, or `key_time - query_time` for bottom-right alignment with a tightly sized cache. When a cache has extra capacity, derive the offset from its valid token positions and mask the unused slots.

## Returns

A tensor with shape `{batch, query_heads, query_time, value_depth}` and dtype FP32 for FP32/BF16 inputs or FP64 for FP64 inputs. For finite Q, K, and V, fully blocked rows return zeros and contribute zero to the gradients. The blocking mask receives no gradient. Additive bias can receive gradients at visible positions.

## Example

One new query follows two cached tokens. The fourth key slot is unused and blocked.

```lua
local sm = require("snowmoon")
local query = sm.zeros({1, 1, 1, 1})
local key = sm.zeros({1, 1, 4, 1})
local value = sm.tensor({2, 4, 6, 100}, {1, 1, 4, 1})
local blocked_slots = sm.tensor({0, 0, 0, 1}, {1, 4})

local output = sm.nn.scaled_dot_product_attention(query, key, value, {
    causal = true,
    query_offset = 2,
    attention_mask = blocked_slots,
})
print(output:get(1, 1, 1, 1))
```

```text
4
```
