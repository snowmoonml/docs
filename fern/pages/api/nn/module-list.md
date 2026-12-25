---
title: "sm.nn.ModuleList"
---

```lua
sm.nn.ModuleList(...)
ModuleList:append(layer)
ModuleList:extend(modules)
ModuleList:clear()
ModuleList:pop()
ModuleList:remove(index)
ModuleList:insert(index, layer)
ModuleList:replace(index, layer)
ModuleList:swap(first, second)
```

Constructs an ordered collection of modules from positional arguments or one dense table.

## Returns

A Module container whose layers are registered as `"1"`, `"2"`, and so on.
Numeric indexing (`layers[1]`), `#layers`, `ipairs(layers)`, parameter
collection, `state_dict`, `train`/`eval`, `apply`, and JIT traversal work like
a native array while the list participates in its parent module's
checkpointing. The container itself is not callable; index its layers from a
parent forward, as in a stack of Transformer blocks.


`append(layer)` and `extend(modules)` add modules at subsequent numeric indices
and return the list after validation.


`clear()` removes all registered child modules and resets numeric indices.


`pop()` detaches and returns the final module, or nil when empty.


`remove(index)` detaches and returns the module at the one-based index, reindexing remaining entries.


`insert(index, value)` inserts at the given one-based slot and reindexes entries.


`replace(index, value)` replaces an entry at the one-based index.


`swap(first, second)` swaps entries at two one-based indices.
