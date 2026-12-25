---
title: "sm.nn.Sequential"
---

```lua
sm.nn.Sequential(...)
Sequential:append(layer)
Sequential:extend(modules)
Sequential:clear()
Sequential:pop()
Sequential:remove(index)
Sequential:insert(index, layer)
Sequential:replace(index, layer)
Sequential:swap(first, second)
```

Composes modules in order. Accepts module arguments positionally or one dense table of modules. Each layer receives the previous output.

## Returns

A callable Module whose children are registered as `"1"`, `"2"`, and so on. Parameters appear in `named_parameters()` and `state_dict()` in child order. `train()` and `eval()` propagate to all children, and `sm.jit` can compile the container for inference. An empty sequence returns its input unchanged.


`append(layer)` registers one additional module at the next numeric child
name and returns the sequence. `extend(modules)` appends a dense module table
or module arguments after validating all entries.


`clear()` removes all registered child modules and resets the layer list.


`pop()` detaches and returns the final layer, or nil when empty.


`remove(index)` detaches and returns the layer at the one-based index, reindexing the remaining layers.


`insert(index, value)` inserts at the given one-based slot and reindexes entries.


`replace(index, value)` replaces an entry at the one-based index.


`swap(first, second)` swaps entries at two one-based indices.
