---
title: "sm.nn.KVCache"
---

```lua
sm.nn.KVCache(options)
KVCache:length()
KVCache:capacity()
KVCache:allocated_capacity()
KVCache:window_size()
KVCache:sink_tokens()
KVCache:retained_length()
KVCache:retained_capacity()
KVCache:truncate(length)
KVCache:reorder(sources)
KVCache:reset()
```

Allocate one inference cache per attention layer and decoding batch. Set
`batch`, KV `heads`, `key_depth`, and `capacity`. `value_depth`
defaults to `key_depth`. The storage dtype defaults to FP32 and accepts
`"float32"`, `"float64"`, or `"bfloat16"`; float64 caches preserve FP64
attention and gradients, while BF16 caches keep FP32 attention math.

Call [scaled dot-product attention](/api/nn/scaled-dot-product-attention)
with `{ cache = cache }` inside `sm.no_grad`. New key and value chunks
use `{batch, heads, time, depth}` and must align with the new query
positions. Use `length()` as the logical position offset before appending.
`truncate(n)` retains a prefix, and `reset()` clears the length while
reusing allocated buffers.

By default the cache stores the full dense prefix using lazy backing growth:
`allocated_capacity()` starts at `0` and grows as needed up to the logical
`capacity()`, preserving earlier entries and reusing grown buffers across
`truncate`/`reset`. Set `preallocate = true` to reserve the full backing
capacity on the first successful append when the maximum request length is
known. This option requires a dense cache and is unavailable with `window_size`.
It can reduce growth allocations at the cost of committing the full capacity
up front. A failed append leaves the populated prefix and backing
capacity available for a retry. `reorder(sources)` copies live entries into
the requested batch order and preserves the backing capacity. Duplicate row
indices let beams share a prefix and append their own suffixes. An identity
order supplied as a Lua array or CPU index tensor reuses the current buffers.
Set optional positive
`window_size` and non-negative `sink_tokens` (requires `window_size`) to
enable compact retention: only the first `sink_tokens` positions and the most
recent `window_size` positions of the logical sequence are stored for future
attention calls. `length()` remains the logical total length and `capacity()`
the logical maximum; `retained_length()` and `retained_capacity()` report the
compact storage, with `window_size()`/`sink_tokens()` exposing the retention
configuration (`nil`/`0` for a dense cache). Attention options must request a
window/sink no larger than the cache's retention (`compact KV cache requires
attention window_size`). `truncate(n)` on a compact cache rejects targets whose
retained positions were already evicted; `reset()` always works. With compact
retention, `Attention` requires matching window/sink options and rejects
`padding_mask`/`attention_mask` for now; direct `scaled_dot_product_attention`
supports compact cached causal scope calls without user masks. The full logical
append is still considered when writing a chunk, so multi-token chunks produce
the same output as an uncached call while future storage remains compact.
