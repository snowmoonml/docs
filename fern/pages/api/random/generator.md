---
title: "sm.random.generator"
---

```lua
sm.random.generator(seed)
```

Creates a stateful Philox generator at counter zero.

## Parameters

`seed` is a nonnegative exact Lua integer or a compatible 64-bit LuaJIT integer.

## Returns

A Generator supporting [state_dict](/api/random/state-dict), [load_state_dict](/api/random/load-state-dict), and [prepare_load_state_dict](/api/random/prepare-load-state-dict).
