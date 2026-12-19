---
title: "Module:named_parameters"
---

```lua
Module:named_parameters()
```

Returns an iterator that yields a dotted name followed by its Tensor. The traversal order matches [`parameters()`](/api/nn/module-parameters). Tied parameters and shared child modules appear at their first path.

Constructor entries without an explicit name use paths such as `_parameters.1` and `_children.1.weight`. Register a name to give an existing positional entry a stable path without moving it.

```lua
local sm = require("snowmoon")
local model = sm.nn.Module(function(self, x) return self.head(x) end)
model:register_module("head", sm.nn.Linear(2, 3, 42))
for name, _ in model:named_parameters() do
    print(name) -- head.weight, then head.bias
end
```
