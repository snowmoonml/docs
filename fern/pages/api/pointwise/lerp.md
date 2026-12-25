---
title: "sm.lerp"
---

```lua
sm.lerp(start, finish, weight)
Tensor:lerp(finish, weight)
```

Returns `start + weight * (finish - start)` for a finite numeric or broadcast tensor weight with autograd.
