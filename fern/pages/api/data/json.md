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
options accept `max_depth`. `decode` parses strict JSON with duplicate-key
rejection and optional `max_depth`, preserving `json.array`/`json.object`
metatables.
