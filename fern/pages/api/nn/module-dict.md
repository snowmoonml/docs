---
title: "sm.nn.ModuleDict"
---

```lua
sm.nn.ModuleDict(options)
ModuleDict:keys()
ModuleDict:values()
ModuleDict:items()
ModuleDict:get(name)
ModuleDict:has(name)
ModuleDict:set(name, child)
ModuleDict:setdefault(name, default)
ModuleDict:rename(old, new)
ModuleDict:swap(first, second)
ModuleDict:remove(name)
ModuleDict:pop(name)
ModuleDict:clear()
ModuleDict:update(options)
```

Stores named child modules from a plain table with nonempty dotted-free names.
`keys`/`values`/`items` return sorted iterators; `get`/`has` lookup by name;
`set` registers or replaces one module; `update` validates and applies a table
of modules; `remove` detaches one child or returns nil; `clear` removes all
children. The container is not callable and rejects module cycles.


`setdefault(name, default)` returns the existing child or registers and returns
`default`.


`pop(name)` is an alias for `remove(name)` returning the detached module.


`rename(old, new)` renames a child key, rejecting missing sources and existing targets.


`swap(first, second)` swaps child modules stored under two existing names.
