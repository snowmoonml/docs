---
title: "sm.checkpoint.write_config"
---

```lua
sm.checkpoint.write_config(path, config, options)
```

Encodes a Lua configuration table with strict JSON encoding and atomically
writes it. Options accept boolean `overwrite` (default `false`); existing files
are rejected unless overwrite is enabled. Arrays/objects use `json.array` and
`json.object` metatables or dense/string-keyed plain tables. Returns the
resolved destination path.
