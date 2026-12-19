---
title: "Module:state_dict"
---

```lua
Module:state_dict()
```

Returns a plain Lua table from dotted names to independent tensors, on the same devices and with the same dtypes as their sources. It contains registered parameters and persistent buffers, including those of registered child modules. Later updates to the model leave the snapshot values intact.

A tied tensor appears at its first parameter path, or its first persistent buffer path if it has no parameter path. Shared child modules use their first path. Distinct state tensors must have separate backing storage.

```lua
local best = model:state_dict()
-- After further training, restore the saved values.
model:load_state_dict(best)
```

For a disk checkpoint, pass the model directly to the synchronous writer. [Checkpoint save](/api/checkpoint/save)
