---
title: "sm.checkpoint.read_config"
---

```lua
sm.checkpoint.read_config(path, options)
```

Reads and decodes a strict RFC 8259 JSON configuration file. Options accept
`max_depth`; non-object roots, duplicate keys, invalid UTF-8, and malformed
JSON raise errors. Requires eager execution.
