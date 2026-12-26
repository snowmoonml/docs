---
title: "sm.masked_fill"
---

```lua
sm.masked_fill(input, mask, value)
Tensor:masked_fill(mask, value)
sm.masked_scatter(input, mask, source)
Tensor:masked_scatter(mask, source)
```

Replaces elements where `mask` is nonzero with a stacked number or tensor
`value`, preserving the input dtype/device. Mask and value follow `sm.where`
broadcasting and gradient rules.


`masked_scatter` replaces true mask positions with consecutive elements from
the flattened `source`, requiring a boolean broadcastable mask, matching
dtype/device, and enough source elements. Unused source elements receive zero
gradient. During `sm.export_onnx`, `masked_scatter` lowers to a dynamic
`NonZero`/`Range`/`Gather`/`ScatterElements` graph preserving the static input
shape. `masked_select` remains an eager-only capture error because its output
length depends on mask values.
