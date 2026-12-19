---
title: "Module:load_state_dict"
---

```lua
Module:load_state_dict(saved)
```

Copies a plain state table into the model and returns the module. The table must match the model's state keys and every destination shape and dtype. Values can come from CPU or CUDA. Loading reports incompatible entries before applying any of the values.

The module keeps its registered tensor objects, so an optimizer that holds them still refers to the same parameters. Load between training updates. To restore optimizer state as well, pass both objects to the checkpoint loader. [Module:state_dict](/api/nn/module-state-dict) · [Checkpoint load](/api/checkpoint/load)
