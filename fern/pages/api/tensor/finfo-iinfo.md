---
title: "sm.finfo"
---

```lua
sm.finfo(name)
sm.iinfo(name)
```

Returns dtype metadata tables. `finfo` supports `float32`, `float64`, `float16`,
and `bfloat16`, returning `bits`, `eps`, `max`, `min`, and smallest normal
`tiny`. `iinfo` supports `int32` and `int64` returning `bits`, `min`, and `max`
(int64 bounds are cdata integers).
