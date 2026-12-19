---
title: "Module:named_buffers"
---

```lua
Module:named_buffers()
```

Returns an iterator yielding the dotted name, Tensor, and `persistent` boolean for each registered buffer. The module's own buffers come first in registration order, followed by its children in registration order. An unnamed positional child can yield a path such as `_children.1.position_ids`.

Shared child modules are visited at their first path. If two registered names refer to the same tensor, both names appear with their own persistence flag. [Module:register_buffer](/api/nn/module-register-buffer)

```lua
for name, tensor, persistent in model:named_buffers() do
    print(name, tensor:dtype(), persistent)
end
```
