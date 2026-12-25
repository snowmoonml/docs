---
title: "Tensor:dtype"
---

```lua
Tensor:dtype()
sm.dtype(input)
sm.is_floating_point(input)
sm.is_integer(input)
sm.is_bool(input)
```

Returns the storage dtype name as a string.


`sm.dtype(input)` is the top-level functional form. Returns the storage dtype name string for a tensor.


`sm.is_floating_point`, `sm.is_integer`, and `sm.is_bool` return booleans for
the corresponding dtype categories.
