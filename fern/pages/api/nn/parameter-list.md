---
title: "sm.nn.ParameterList"
---

```lua
sm.nn.ParameterList(...)
ParameterList:append(parameter)
ParameterList:extend(parameters)
ParameterList:clear()
ParameterList:pop()
ParameterList:remove(index)
ParameterList:insert(index, parameter)
ParameterList:replace(index, parameter)
ParameterList:swap(first, second)
```

Holds a dense sequence of tensors as registered module parameters, exposed by
one-based numeric indexing and `parameters()`. Accepts positional tensors or a
single dense tensor table. The container is not callable.


`append` registers one tensor at the next numeric index; `extend` validates and
appends a dense tensor table or tensor arguments. Both return the list.


`clear()` removes all registered parameters and resets numeric indices.


`pop()` detaches and returns the final parameter, or nil when empty.


`remove(index)` detaches and returns the parameter at the one-based index, reindexing remaining entries.


`insert(index, value)` inserts at the given one-based slot and reindexes entries.


`replace(index, value)` replaces an entry at the one-based index.


`swap(first, second)` swaps entries at two one-based indices.
