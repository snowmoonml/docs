---
title: "sm.memory.set_limit"
---

```lua
sm.memory.set_limit(bytes)
```

Caps bytes reserved by Snowmoon's CUDA caching allocator.

## Parameters

Pass a nonnegative integer or `nil` to remove the cap.

## Returns

No values. Applying a lower cap can trim cached blocks.

## Errors

Raises if the live allocation footprint cannot fit within the new limit.
