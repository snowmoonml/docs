---
title: "Take-while and drop-while stream sources"
---

```lua
sm.data.take_while(source, options)
sm.data.drop_while(source, options)
```

`take_while` yields records while a boolean `predicate` holds and then stops
without consuming the failing record. Options require `predicate` and a
nonempty `take_id` that participates in the fingerprint
`take-while-v1:<take_id>:<source-fingerprint>`.

`drop_while` ignores leading records while `predicate` is true, then yields the
failing record and all remaining records. Options require `predicate` and a
nonempty `drop_id`, with fingerprint
`drop-while-v1:<drop_id>:<source-fingerprint>`. Both wrappers validate and copy
source cursors, support cursor rollback/replay, require eager execution, and
close their underlying source.
