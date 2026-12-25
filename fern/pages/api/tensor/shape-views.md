---
title: "Flatten, squeeze, unsqueeze, and contiguous"
---

```lua
sm.flatten(input, start_axis, end_axis)
sm.ravel(input)
Tensor:ravel()
Tensor:flatten(start_axis, end_axis)
sm.squeeze(input, axis)
Tensor:squeeze(axis)
sm.unsqueeze(input, axis)
Tensor:unsqueeze(axis)
Tensor:contiguous()
sm.contiguous(input)
```

Shape manipulation helpers for packed and strided tensors.

## Parameters and behavior

- `flatten` merges an inclusive one-based axis range into one extent. Defaults flatten all axes; negative end axes count from the right. The input is returned unchanged when the range is already one axis; non-contiguous inputs are packed with a contiguous copy first.
- `squeeze` removes one extents of size one, or all of them when `axis` is omitted. `unsqueeze` inserts a new extent-one axis at a one-based position (`1..rank+1`); negative axes count from the right. Both are zero-copy views sharing storage and version counters and support autograd and JIT.
- `contiguous` returns the tensor itself when already contiguous and otherwise returns a contiguous copy in logical order. Gradients flow through the copy.

`sm.flatten` and `Tensor:flatten` are eager/composite helpers; the other methods are available as Tensor and top-level registry operations where applicable.


`sm.ravel(input)` flattens all axes into one dimension.
