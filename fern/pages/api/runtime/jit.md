---
title: "sm.jit"
---

```lua
sm.jit(fn)
```

Returns a callable that captures and replays a supported tensor function by input signature.

## Parameters

`fn` accepts tensor inputs and returns one or more captured tensors. Use supported functional operations and pass changing tensor values as inputs.

## Capture and replay

Each wrapper caches up to 16 input signatures. A signature includes each argument's device, dtype, shape, and strides, plus which positions contain the same tensor object. Lua values read from a closure are evaluated during capture. Pass a scalar tensor for a value that changes between calls with the same signature.

## Returns

A callable. Eligible untracked pointwise regions can fuse. Tracked replays record gradients through eager registry operations.

## Errors

Raises for unsupported capture operations, including reading tensor values, in-place writes, and calling inside BF16 autocast or a remat region.

## Example

```lua
local sm = require("snowmoon")
local scale = sm.jit(function(x, gain) return x * gain end)
local x = sm.tensor({2, 4})
print(scale(x, sm.tensor({2}, {})):get(2)) -- 8
print(scale(x, sm.tensor({3}, {})):get(2)) -- 12
```
