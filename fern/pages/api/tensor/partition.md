---
title: "Split, chunk, and pad"
---

```lua
sm.split(input, sizes, axis)
Tensor:split(sizes, axis)
sm.chunk(input, count, axis)
Tensor:chunk(count, axis)
sm.pad(input, widths, options)
Tensor:pad(widths, options)
```

`split` returns a Lua array of views. Supply a positive split size or a list of
explicit sizes that sum to the axis extent. With a fixed split size, the final
view can be shorter. `chunk` returns exactly `count` views, assigning one
extra element to the first views when the extent does not divide evenly.
Trailing views can be empty. Both default to axis 1 and share storage and
version counters with the input.

`pad` allocates a tensor with the same dtype and device. Supply one
`{before, after}` pair of nonnegative widths per axis. The optional
`{ value = scalar }` changes the constant fill from zero. Backward
selects the original input region.
