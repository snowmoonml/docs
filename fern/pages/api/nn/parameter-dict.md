---
title: "sm.nn.ParameterDict"
---

```lua
sm.nn.ParameterDict(options)
ParameterDict:keys()
ParameterDict:values()
ParameterDict:items()
ParameterDict:get(name)
ParameterDict:has(name)
ParameterDict:remove(name)
ParameterDict:pop(name)
ParameterDict:update(options)
ParameterDict:set(name, parameter)
ParameterDict:setdefault(name, default)
ParameterDict:swap(first, second)
ParameterDict:rename(old, new)
ParameterDict:clear()
```

Holds a plain string-keyed table of tensors as registered module parameters,
exposed by named indexing, `get_parameter`, and `parameters()`. Names must be
nonempty strings and values must be tensors. The container is not callable.


`keys`, `values`, and `items` return iterators over names/parameters in sorted
name order. `get(name)` returns the named parameter or nil.


`update(options)` registers or replaces named parameters from a plain tensor
table after validating all entries, preserving sorted key order.


`has(name)` reports whether a named parameter exists.


`remove(name)` detaches and returns the named parameter or `nil` when absent.


`set(name, parameter)` registers or replaces one named parameter and returns
the dictionary; `clear()` removes all parameters.


`setdefault(name, default)` returns the existing parameter or registers and
returns `default`.


`pop(name)` is an alias for `remove(name)` returning the detached parameter.


`rename(old, new)` renames a parameter key, rejecting missing sources and existing targets.


`swap(first, second)` swaps the values stored under two existing names.
