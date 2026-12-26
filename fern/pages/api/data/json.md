---
title: "sm.json"
---

```lua
sm.json.encode(value, options)
sm.json.decode(source, options)
```

Strict RFC 8259 JSON encoder/decoder. `encode` supports booleans, finite
numbers, valid UTF-8 strings, `json.null`, plain tables, and explicit
`json.array`/`json.object` metatables with deterministic sorted object keys;
options accept `max_depth` and optional non-negative exact integer `indent`
(pretty-prints with newlines and that many spaces per level; omitted produces
compact deterministic JSON). `decode` parses strict JSON with duplicate-key
rejection and optional `max_depth`, preserving `json.array`/`json.object`
metatables.
