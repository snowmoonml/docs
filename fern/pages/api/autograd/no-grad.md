---
title: "sm.no_grad"
---

```lua
sm.no_grad(fn, ...)
```

Calls `fn(...)` with gradient recording disabled in the current scope.

## Returns

All values returned by the callback. The previous recording state is restored on return or error.
