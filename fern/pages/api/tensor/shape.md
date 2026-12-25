---
title: "Tensor:shape"
---

```lua
Tensor:shape()
sm.shape(input)
sm.size(input)
```

Returns a new Lua array of extents in axis order. A scalar returns an empty array.


`sm.shape(input)` is the top-level functional form. Returns a new dense array of input shape extents.
