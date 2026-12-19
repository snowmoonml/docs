---
title: "Module:register_buffer"
---

```lua
Module:register_buffer(name, tensor, options)
```

Registers a Tensor as a named module buffer and returns the module. The name must be nonempty, contain no dots, and be available on the module. The tensor is accessible as `module[name]`. Update its contents through tensor methods. The registered name stays bound to the same tensor object.

`options.persistent` defaults to `true`. Use `false` for values the module can rebuild, such as generated IDs or an attention mask. The buffer iterator lists both kinds. Module state and checkpoints taken from the module include persistent buffers. [Module:named_buffers](/api/nn/module-named-buffers) · [Module:state_dict](/api/nn/module-state-dict)

```lua
layer:register_buffer("running_mean", running_mean)
layer:register_buffer("position_ids", ids, { persistent = false })
```
