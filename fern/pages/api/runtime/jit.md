---
title: "sm.jit"
---

```lua
sm.jit(fn)
sm.jit_export(compiled)
sm.jit_import(serialized)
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


## Trace serialization

`sm.jit_export(compiled)` serializes the graph used by the most recent
successful call to a compiled function or module as JSON
(`snowmoon-jit-trace-v1`). Call it at least once before exporting. The payload
records input device, dtype, shape, strides, and which arguments were the same
object. It includes concrete random keys and exact unsigned 64-bit arguments
used by operations such as `random.fold_in` and `randint`, and preserves
non-finite numeric node arguments (`nan`, `inf`, `-inf`) in tagged JSON values
so attention masks and similar constants replay exactly.

For modules, the export snapshots the referenced parameters and buffers at
export time and preserves their shapes, dtypes, and strides. Imported state
has read-only storage. Gradients can flow to the callable's tensor inputs.
To export a module whose last call passed a registered tensor as an argument,
call it again with a distinct input object. Trace export rejects stateful
buffer updates such as BatchNorm training and custom extension nodes.

`sm.jit_import(serialized)` validates the payload and returns a callable that
replays the captured graph. Inputs must match the captured argument count,
device, dtype, shape, strides, and repeated argument pattern. Random-key
positions require immutable keys. Re-export earlier multi-input traces
that lack argument identity metadata. The imported callable participates in
autograd and rejects calls inside another capture or export region. It replays
one fixed specialization. Keep the payload version pinned when persisting it
across Snowmoon upgrades.
