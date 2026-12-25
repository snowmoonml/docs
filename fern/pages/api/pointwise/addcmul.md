---
title: "sm.addcmul"
---

```lua
sm.addcmul(input, tensor1, tensor2, value)
Tensor:addcmul(tensor1, tensor2, value)
```

Returns `input + value * (tensor1 * tensor2)` with broadcast and autograd semantics of the underlying registry operations; `value` defaults to `1`.
