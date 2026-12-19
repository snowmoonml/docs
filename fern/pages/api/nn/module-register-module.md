---
title: "Module:register_module"
---

```lua
Module:register_module(name, child)
```

Registers a child Module and makes it available as `module[name]`. Returns the parent module. The name must be a nonempty, unused member name without dots. Child parameter names start with this name followed by a dot.

Multiple names may refer to the same child. Parameter traversal visits the first registration path. Registration raises an error if it would create a module cycle.
