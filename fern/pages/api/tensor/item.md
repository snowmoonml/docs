---
title: "Tensor:item"
---

```lua
Tensor:item()
sm.item(input)
```

Returns the single value of a one-element tensor of any shape, including a scalar created with `sm.full({}, value)`. Uses the same element decoding and device readback semantics as `Tensor:get()`. Raises when the tensor has more than one element or is symbolic inside capture.
