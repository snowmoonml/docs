---
title: "sm.memory.scope"
---

```lua
sm.memory.scope(fn, ...)
```

Calls a function and runs Lua garbage collection on scope exit, including after a callback error.

## Returns

The callback's results on success. Unreachable tensor storage can return to its allocator.
