---
title: "Module:register_parameter"
---

```lua
Module:register_parameter(name, tensor)
```

Registers a Tensor for parameter enumeration and makes it available as `module[name]`. Returns the module. The name must be a nonempty, unused member name without dots. Applying this to a tensor already in the module's positional constructor list keeps its existing position.

Update a registered tensor's values by operating on the tensor itself. A registered name remains bound to the same tensor object.

```lua
local sm = require("snowmoon")
local layer = sm.nn.Module(function(self, x) return x * self.scale end)
layer:register_parameter("scale", sm.ones({}, { requires_grad = true }))
```
