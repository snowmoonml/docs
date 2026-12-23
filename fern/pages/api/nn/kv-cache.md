---
title: "sm.nn.KVCache"
---

```lua
sm.nn.KVCache(options)
KVCache:length()
KVCache:capacity()
KVCache:truncate(length)
KVCache:reorder(sources)
KVCache:reset()
```

Allocate one inference cache per attention layer and decoding batch. Set
`batch`, KV `heads`, `key_depth`, and `capacity`. `value_depth`
defaults to `key_depth`. The storage dtype defaults to FP32.

Call [scaled dot-product attention](/api/nn/scaled-dot-product-attention)
with `{ cache = cache }` inside `sm.no_grad`. New key and value chunks
use `{batch, heads, time, depth}` and must align with the new query
positions. Use `length()` as the position offset before appending.
`truncate(n)` retains a prefix, and `reset()` clears the length while
reusing allocated buffers.
