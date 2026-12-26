---
title: "sm.nn.ZeroPad2d"
---

```lua
sm.nn.ZeroPad2d(padding)
sm.nn.ConstantPad2d(padding, value)
sm.nn.ZeroPad1d(padding)
sm.nn.ConstantPad1d(padding, value)
sm.nn.ZeroPad3d(padding)
sm.nn.ConstantPad3d(padding, value)
sm.nn.ReflectionPad2d(padding)
sm.nn.ReplicationPad2d(padding)
sm.nn.ReflectionPad1d(padding)
sm.nn.ReplicationPad1d(padding)
sm.nn.ReflectionPad3d(padding)
sm.nn.ReplicationPad3d(padding)
sm.nn.CircularPad1d(padding)
sm.nn.CircularPad2d(padding)
sm.nn.CircularPad3d(padding)
sm.nn.circular_pad1d(input, padding)
sm.nn.circular_pad2d(input, padding)
sm.nn.circular_pad3d(input, padding)
sm.nn.pad(input, padding, options)
```

Pads channels-last spatial or sequence tensors. The 2D forms pad the final two
spatial axes of `{..., height, width, channels}` tensors with a non-negative
integer or dense four-entry array `{left, right, top, bottom}`. The 1D forms pad
the time axis of `{..., time, channels}` tensors with a non-negative integer or
dense two-entry array `{left, right}`. The 3D forms pad
`{..., depth, height, width, channels}` tensors with an integer or six-entry
array `{left, right, top, bottom, front, back}`. `ZeroPad2d` fills with zero;
`ConstantPad2d` fills with a finite numeric `value` (default `0`). Supports
float32, float64, and bfloat16 with gradient preservation.


`ReflectionPad2d` and `ReplicationPad2d` pad channels-last 2D inputs using
reflected or replicated edge indices along height and width. Reflection
padding must be smaller than the corresponding input extent.


1D forms pad time on `{..., time, channels}` tensors using scalar/two-entry
padding; 3D forms pad `{..., depth, height, width, channels}` using six-entry
padding `{left, right, top, bottom, front, back}`. Reflection padding must be
smaller than the corresponding extent.


Circular padding wraps indices periodically along the padded spatial or
sequence axes and supports the same channels-last layouts, dtypes, and
autograd behavior as the other padding modules and functional wrappers.


`sm.nn.pad`/`sm.nn.functional.pad` accepts either the low-level per-axis
`{before, after}` width pairs with `{ value = ... }` or a flat dense numeric
padding array (`2`, `4`, `6`, ... entries up to the spatial rank, channels-last
convention excluding the final channel axis) plus optional `mode`
(`"constant"` default, `"reflect"`, `"replicate"`, or `"circular"`). Flat
padding uses the standard `{left, right, top, bottom, front, back}` ordering
from the trailing spatial axis backward; `value` is accepted only in constant
mode, and non-constant modes delegate to the matching Reflection/Replication/
Circular padding modules with the same validation and autograd behavior.


`Unfold`/`Fold` and `unfold`/`fold` are aliases of the 2D channels-last
patch unfolding and reconstruction APIs.
