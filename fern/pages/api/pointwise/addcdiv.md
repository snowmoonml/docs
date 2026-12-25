---
title: "sm.addcdiv"
---

```lua
sm.addcdiv(input, tensor1, tensor2, value)
Tensor:addcdiv(tensor1, tensor2, value)
```

Returns `input + value * (tensor1 / tensor2)` with broadcast and autograd semantics; `value` defaults to `1`.
