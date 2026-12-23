---
title: "sm.nn.ModuleList"
---

```lua
sm.nn.ModuleList(...)
```

Constructs an ordered collection of modules from positional arguments or one dense table.

## Returns

A Module container whose layers are registered as `"1"`, `"2"`, and so on.
Numeric indexing (`layers[1]`), `#layers`, `ipairs(layers)`, parameter
collection, `state_dict`, `train`/`eval`, `apply`, and JIT traversal work like
a native array while the list participates in its parent module's
checkpointing. The container itself is not callable; index its layers from a
parent forward, as in a stack of Transformer blocks.
